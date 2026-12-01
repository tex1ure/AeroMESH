"""
Automated unit & integration tests for Automatic Multi-Node Model Check & Peer Model Sync.
Covers:
  - Deterministic GGUF header inspection & fingerprinting (head/mid/tail mutation sensitivity)
  - Strict filename confinement & SSRF host validation
  - Challenge-response HMAC-SHA256 authentication (fail-closed on wrong/empty secret)
  - Pure multi-node comparison matrix classification (verified, missing, mismatch, pull source)
  - End-to-end TCP push, pull, and resumable .part recovery between two live PeerModelSyncServer nodes
"""

import asyncio
import os
import struct
import tempfile
import unittest

from peer_model_sync import (
    SYNC_PART_SUFFIX,
    PeerModelSyncServer,
    PeerSyncJobManager,
    build_cluster_model_matrix,
    build_local_model_manifest,
    fetch_peer_manifest,
    inspect_gguf_file,
    resolve_confined_gguf,
    validate_gguf_filename,
    validate_peer_host,
)


def _write_fake_gguf(path: str, payload_bytes: bytes = b"\x11" * 4096, tensor_count: int = 128, kv_count: int = 24) -> None:
    header = b"GGUF" + struct.pack("<IQQ", 3, tensor_count, kv_count)
    with open(path, "wb") as f:
        f.write(header)
        f.write(payload_bytes)


class TestPeerModelSyncUnit(unittest.TestCase):
    def test_gguf_inspection_and_mutation_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "DeepSeek-R1-14B-Q4_K_M.gguf")
            p2 = os.path.join(tmp, "DeepSeek-R1-14B-Q4_K_M_copy.gguf")
            p3 = os.path.join(tmp, "corrupt.gguf")

            body = os.urandom(2 * 1024 * 1024 + 512 * 1024)  # 2.5 MiB -> exercises head + mid + tail
            _write_fake_gguf(p1, body, tensor_count=291, kv_count=32)
            _write_fake_gguf(p2, body, tensor_count=291, kv_count=32)

            # Mutate a single byte near the middle
            mutated = bytearray(body)
            mutated[len(mutated) // 2] ^= 0xFF
            _write_fake_gguf(p3, bytes(mutated), tensor_count=291, kv_count=32)

            i1 = inspect_gguf_file(p1)
            i2 = inspect_gguf_file(p2)
            i3 = inspect_gguf_file(p3)

            self.assertTrue(i1["gguf_valid"])
            self.assertEqual(i1["gguf_version"], 3)
            self.assertEqual(i1["tensor_count"], 291)
            self.assertEqual(i1["quant"], "Q4_K_M")
            self.assertEqual(i1["fingerprint"], i2["fingerprint"])
            self.assertNotEqual(i1["fingerprint"], i3["fingerprint"])

    def test_non_gguf_flagged_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = os.path.join(tmp, "fake.gguf")
            with open(bad, "wb") as f:
                f.write(b"NOT_GGUF_DATA_12345678901234567890")
            info = inspect_gguf_file(bad)
            self.assertFalse(info["gguf_valid"])

    def test_security_filename_and_host_validation(self):
        for bad_name in ("../secret.gguf", "a/b.gguf", "a\\b.gguf", "model.bin", ".aeromesh_ephemeral_1.gguf", "x.stage1.gguf", ""):
            with self.assertRaises(ValueError, msg=f"Should reject {bad_name!r}"):
                validate_gguf_filename(bad_name)

        self.assertEqual(validate_gguf_filename("Qwen2.5-7B-Q4_K_M.gguf"), "Qwen2.5-7B-Q4_K_M.gguf")

        with self.assertRaises(ValueError):
            validate_peer_host("169.254.169.254:50054")
        with self.assertRaises(ValueError):
            validate_peer_host("0.0.0.0:50054")
        with self.assertRaises(ValueError):
            validate_peer_host("224.0.0.1:50054")
        with self.assertRaises(ValueError):
            validate_peer_host("192.168.1.5:80")
        self.assertEqual(validate_peer_host("100.64.0.29"), ("100.64.0.29", 50054))

        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "models"), exist_ok=True)
            _write_fake_gguf(os.path.join(tmp, "outside.gguf"))
            with self.assertRaises(ValueError):
                resolve_confined_gguf("../outside.gguf", [os.path.join(tmp, "models")])

    def test_cluster_model_matrix_classifications(self):
        local = [
            {"name": "match.gguf", "quant": "Q4_K_M", "size_bytes": 1000, "size_label": "1.0 KB", "fingerprint": "a" * 64, "fingerprint_short": "AAAAAAAAAAAA"},
            {"name": "only-local.gguf", "quant": "Q8_0", "size_bytes": 2000, "size_label": "2.0 KB", "fingerprint": "b" * 64, "fingerprint_short": "BBBBBBBBBBBB"},
            {"name": "conflict.gguf", "quant": "Q4_K_M", "size_bytes": 3000, "size_label": "3.0 KB", "fingerprint": "c" * 64, "fingerprint_short": "CCCCCCCCCCCC"},
        ]
        peers = [
            {
                "id": "p1",
                "node_name": "Worker-RTX4060",
                "host": "100.64.0.29",
                "worker_endpoint": "100.64.0.29:50052",
                "sync_port": 50054,
                "status": "online",
                "models": [
                    {"name": "match.gguf", "quant": "Q4_K_M", "size_bytes": 1000, "size_label": "1.0 KB", "fingerprint": "a" * 64, "fingerprint_short": "AAAAAAAAAAAA"},
                    {"name": "conflict.gguf", "quant": "Q4_K_M", "size_bytes": 3000, "size_label": "3.0 KB", "fingerprint": "d" * 64, "fingerprint_short": "DDDDDDDDDDDD"},
                    {"name": "only-peer.gguf", "quant": "Q4_K_M", "size_bytes": 4000, "size_label": "4.0 KB", "fingerprint": "e" * 64, "fingerprint_short": "EEEEEEEEEEEE"},
                ],
            }
        ]
        report = build_cluster_model_matrix(local, peers, target_model="conflict.gguf")
        by_name = {m["name"]: m for m in report["models"]}
        self.assertEqual(by_name["match.gguf"]["overall_status"], "ready")
        self.assertEqual(by_name["only-local.gguf"]["overall_status"], "needs_sync")
        self.assertEqual(by_name["conflict.gguf"]["overall_status"], "mismatch")
        self.assertEqual(by_name["only-peer.gguf"]["overall_status"], "missing_locally")
        self.assertEqual(report["selected"]["name"], "conflict.gguf")
        self.assertEqual(report["selected"]["overall_status"], "mismatch")


class TestPeerModelSyncEndToEnd(unittest.TestCase):
    def test_live_tcp_auth_manifest_push_and_resumable_pull(self):
        async def _scenario():
            with tempfile.TemporaryDirectory() as dir_a, tempfile.TemporaryDirectory() as dir_b:
                secret = "0123456789abcdef0123456789abcdef"
                model_push = "PushModel-Q4_K_M.gguf"
                model_pull = "PullModel-Q8_0.gguf"
                payload_push = os.urandom(384 * 1024)
                payload_pull = os.urandom(512 * 1024)

                path_a_push = os.path.join(dir_a, model_push)
                path_b_pull = os.path.join(dir_b, model_pull)
                _write_fake_gguf(path_a_push, payload_push)
                _write_fake_gguf(path_b_pull, payload_pull)

                srv_b = PeerModelSyncServer(
                    get_secret=lambda: secret,
                    get_models_dirs=lambda: [dir_b],
                    get_primary_dir=lambda: dir_b,
                    get_node_meta=lambda: {"node_name": "Node-B", "gpu": "RTX 4060", "cluster_fingerprint": "KEY-TEST-0001"},
                )
                port_b = await srv_b.start(bind_host="127.0.0.1", port=0)

                try:
                    # 1. Wrong secret must fail closed with PermissionError
                    with self.assertRaises(PermissionError):
                        await fetch_peer_manifest("127.0.0.1", port_b, "wrong-secret-value")

                    # 2. Valid secret fetches Node-B manifest
                    manifest = await fetch_peer_manifest("127.0.0.1", port_b, secret)
                    self.assertEqual(manifest["node_name"], "Node-B")
                    self.assertEqual([m["name"] for m in manifest["models"]], [model_pull])

                    jobs = PeerSyncJobManager()

                    # 3. Live PUSH (Node A -> Node B)
                    push_job = jobs.start_push("Node-B", "127.0.0.1", port_b, model_push, path_a_push, secret)
                    for _ in range(80):
                        cur = jobs.get_job(push_job["id"])
                        if cur["status"] in ("completed", "error"):
                            break
                        await asyncio.sleep(0.05)
                    final_push = jobs.get_job(push_job["id"])
                    self.assertEqual(final_push["status"], "completed", final_push.get("error"))
                    self.assertEqual(final_push["percent"], 100.0)

                    # Verify exact fingerprint match on Node B after atomic swap
                    dst_b_push = os.path.join(dir_b, model_push)
                    self.assertTrue(os.path.isfile(dst_b_push))
                    self.assertEqual(
                        inspect_gguf_file(path_a_push)["fingerprint"],
                        inspect_gguf_file(dst_b_push)["fingerprint"],
                    )

                    # 4. Live PULL (Node B -> Node A) ignores pre-existing unauthenticated .part files and verifies full SHA-256
                    dst_a_pull = os.path.join(dir_a, model_pull)
                    legacy_part_a = dst_a_pull + SYNC_PART_SUFFIX
                    with open(legacy_part_a, "wb") as part_f:
                        part_f.write(b"UNTRUSTED_POISONED_PREFIX" * 64)

                    pull_job = jobs.start_pull("Node-B", "127.0.0.1", port_b, model_pull, dir_a, secret)
                    for _ in range(80):
                        cur = jobs.get_job(pull_job["id"])
                        if cur["status"] in ("completed", "error"):
                            break
                        await asyncio.sleep(0.05)
                    final_pull = jobs.get_job(pull_job["id"])
                    self.assertEqual(final_pull["status"], "completed", final_pull.get("error"))
                    self.assertEqual(final_pull["resumed_from_bytes"], 0)
                    self.assertEqual(
                        [f for f in os.listdir(dir_a) if ".aeromesh-sync-" in f], []
                    )
                    self.assertEqual(
                        inspect_gguf_file(path_b_pull)["sha256"],
                        inspect_gguf_file(dst_a_pull)["sha256"],
                    )
                    with open(path_b_pull, "rb") as fb, open(dst_a_pull, "rb") as fa:
                        self.assertEqual(fa.read(), fb.read())

                    # 5. Re-run manifest check -> both models now Verified Match!
                    manifest_after = await fetch_peer_manifest("127.0.0.1", port_b, secret)
                    local_after = build_local_model_manifest([dir_a])
                    matrix = build_cluster_model_matrix(
                        local_after,
                        [{"id": "b", "node_name": "Node-B", "host": "127.0.0.1", "sync_port": port_b, "status": "online", "models": manifest_after["models"]}],
                    )
                    for row in matrix["models"]:
                        self.assertEqual(row["overall_status"], "ready")
                finally:
                    await srv_b.stop()

        asyncio.run(_scenario())

    def test_sync_session_and_jobs_revoke_immediately_on_key_rotation(self):
        async def _scenario():
            with tempfile.TemporaryDirectory() as tmp:
                dir_srv = os.path.join(tmp, "srv")
                os.makedirs(dir_srv, exist_ok=True)
                p = os.path.join(dir_srv, "model.gguf")
                _write_fake_gguf(p, b"A" * 512)

                state = {"secret": "key_v1_sync_secret"}
                srv = PeerModelSyncServer(
                    get_secret=lambda: state["secret"],
                    get_models_dirs=lambda: [dir_srv],
                    get_primary_dir=lambda: dir_srv,
                    get_node_meta=lambda: {"node_name": "Sync-Node", "gpu": "Test"},
                )
                port = await srv.start("127.0.0.1", 0)
                try:
                    # 1. Pre-rotation manifest succeeds with key_v1
                    m1 = await fetch_peer_manifest("127.0.0.1", port, "key_v1_sync_secret")
                    self.assertEqual(m1["node_name"], "Sync-Node")

                    # 2. Queue an active job under key_v1 and rotate/revoke mid-flight
                    jm = PeerSyncJobManager()
                    slow_job = jm.start_pull(
                        peer_name="Sync-Node",
                        host="127.0.0.1",
                        port=port,
                        filename="model.gguf",
                        primary_dir=tmp,
                        secret="key_v1_sync_secret",
                    )

                    revoked_conns = await srv.revoke_active_sessions()
                    revoked_jobs = jm.revoke_active_transfers("Cluster key rotated.")
                    state["secret"] = "key_v2_sync_secret"

                    self.assertGreaterEqual(revoked_conns + revoked_jobs, 1)
                    self.assertEqual(jm.get_job(slow_job["id"])["status"], "cancelled")

                    # 3. Old secret is immediately rejected; rotated secret succeeds
                    with self.assertRaises(PermissionError):
                        await fetch_peer_manifest("127.0.0.1", port, "key_v1_sync_secret")
                    m2 = await fetch_peer_manifest("127.0.0.1", port, "key_v2_sync_secret")
                    self.assertEqual(m2["node_name"], "Sync-Node")
                finally:
                    await srv.stop()

        asyncio.run(_scenario())


class TestPeerModelSyncV2Security(unittest.TestCase):
    def test_full_file_sha256_detects_mutation_outside_old_sampled_windows(self):
        from peer_model_sync import compute_file_sha256

        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "UnsampledRegion-7B-Q4_K_M.gguf")
            # 4 MiB body: offset 1.25 MiB sits strictly outside legacy head(1M)/mid(256K)/tail(1M)
            body = bytearray(os.urandom(4 * 1024 * 1024))
            _write_fake_gguf(p, bytes(body))
            h1 = compute_file_sha256(p)
            info1 = inspect_gguf_file(p)
            self.assertEqual(info1["sha256"], h1)
            self.assertEqual(info1["fingerprint"], h1)

            # Mutate 1 byte at offset 1.25 MiB (between legacy head and mid windows)
            mutate_idx = 24 + (1024 * 1024) + (256 * 1024)
            with open(p, "r+b") as f:
                f.seek(mutate_idx)
                orig = f.read(1)
                f.seek(mutate_idx)
                f.write(bytes([orig[0] ^ 0xFF]))
            h2 = compute_file_sha256(p)
            self.assertNotEqual(h1, h2)

    def test_large_file_push_and_pull_succeed_atomically_and_verify_sha256(self):
        from peer_model_sync import compute_file_sha256

        async def _scenario():
            with tempfile.TemporaryDirectory() as dir_a, tempfile.TemporaryDirectory() as dir_b:
                secret = "large-sync-v2-secret-0123456789abcdef"
                # 20 MiB deterministic synthetic GGUF (> old sampled window coverage)
                payload_chunk = (b"AEROMESH_SYNTH_WEIGHT_" * 50)[:1024]
                large_body = payload_chunk * (20 * 1024)
                model_push = "BigPush-20M-Q4_K_M.gguf"
                model_pull = "BigPull-20M-Q4_K_M.gguf"
                src_push = os.path.join(dir_a, model_push)
                src_pull = os.path.join(dir_b, model_pull)
                _write_fake_gguf(src_push, large_body)
                _write_fake_gguf(src_pull, large_body)

                srv_b = PeerModelSyncServer(
                    get_secret=lambda: secret,
                    get_models_dirs=lambda: [dir_b],
                    get_primary_dir=lambda: dir_b,
                    get_node_meta=lambda: {"node_name": "Node-B"},
                )
                port_b = await srv_b.start(bind_host="127.0.0.1", port=0)
                try:
                    jobs = PeerSyncJobManager()
                    pj = jobs.start_push("Node-B", "127.0.0.1", port_b, model_push, src_push, secret)
                    for _ in range(160):
                        if jobs.get_job(pj["id"])["status"] in ("completed", "error", "cancelled"):
                            break
                        await asyncio.sleep(0.05)
                    self.assertEqual(jobs.get_job(pj["id"])["status"], "completed", jobs.get_job(pj["id"]).get("error"))
                    dst_push = os.path.join(dir_b, model_push)
                    self.assertEqual(compute_file_sha256(src_push), compute_file_sha256(dst_push))

                    qj = jobs.start_pull("Node-B", "127.0.0.1", port_b, model_pull, dir_a, secret)
                    for _ in range(160):
                        if jobs.get_job(qj["id"])["status"] in ("completed", "error", "cancelled"):
                            break
                        await asyncio.sleep(0.05)
                    self.assertEqual(jobs.get_job(qj["id"])["status"], "completed", jobs.get_job(qj["id"]).get("error"))
                    dst_pull = os.path.join(dir_a, model_pull)
                    self.assertEqual(compute_file_sha256(src_pull), compute_file_sha256(dst_pull))
                finally:
                    await srv_b.stop()

        asyncio.run(_scenario())

    def test_mitm_attacks_on_20mib_push_and_pull(self):
        """
        Tests live TCP MITM proxy against 20 MiB PUSH and PULL transfers:
          - 1-byte flip in middle DATA frame (outside old sampled offsets) -> AEAD failure + cleanup + preserve existing file
          - 1-byte flip in METADATA frame -> immediate AEAD rejection
          - TCP FIN drop of COMMIT frame -> truncation error + no publication
          - Out-of-order swap & replay of DATA frames -> sequence/AEAD rejection
        """
        import json as _json
        from peer_model_sync import FRAME_COMMIT, FRAME_DATA, FRAME_METADATA, compute_file_sha256

        async def _run_with_mitm(direction: str, scenario: str, existing_content: bytes = b""):
            with tempfile.TemporaryDirectory() as dir_a, tempfile.TemporaryDirectory() as dir_b:
                secret = "mitm-test-secret-0123456789abcdef"
                model_name = "AttackTarget-20M-Q4_K_M.gguf"
                payload_chunk = (b"AES_GCM_CHACHA_PAYLOAD_" * 50)[:1024]
                large_body = payload_chunk * (20 * 1024)

                src_path = os.path.join(dir_a if direction == "push" else dir_b, model_name)
                dst_dir = dir_b if direction == "push" else dir_a
                dst_path = os.path.join(dst_dir, model_name)
                _write_fake_gguf(src_path, large_body)
                if existing_content:
                    with open(dst_path, "wb") as f:
                        f.write(existing_content)

                srv_b = PeerModelSyncServer(
                    get_secret=lambda: secret,
                    get_models_dirs=lambda: [dir_b],
                    get_primary_dir=lambda: dir_b,
                    get_node_meta=lambda: {"node_name": "Node-B"},
                )
                real_port = await srv_b.start(bind_host="127.0.0.1", port=0)

                async def _mitm_handle(c_rd: asyncio.StreamReader, c_wr: asyncio.StreamWriter):
                    s_rd, s_wr = await asyncio.open_connection("127.0.0.1", real_port)
                    # Relay 3 plaintext JSON handshake lines before binary AEAD framing begins
                    async def _relay_handshake():
                        # 1. server banner
                        b_line = await s_rd.readline()
                        c_wr.write(b_line)
                        await c_wr.drain()
                        # 2. client req
                        r_line = await c_rd.readline()
                        s_wr.write(r_line)
                        await s_wr.drain()
                        # 3. server ack
                        a_line = await s_rd.readline()
                        c_wr.write(a_line)
                        await c_wr.drain()

                    await _relay_handshake()

                    async def _pipe_frames(src_r, dst_w, transform_sender_stream: bool):
                        buffered_frame = None
                        try:
                            while True:
                                hdr = await src_r.readexactly(14)
                                ftype, flags, seq_no, ct_len = struct.unpack(">BBQI", hdr)
                                body = await src_r.readexactly(ct_len)

                                if transform_sender_stream:
                                    if scenario == "flip_metadata" and ftype == FRAME_METADATA:
                                        mut = bytearray(body)
                                        mut[len(mut) // 2] ^= 0x01
                                        body = bytes(mut)
                                    elif scenario == "flip_mid_data" and ftype == FRAME_DATA and seq_no == 5:
                                        mut = bytearray(body)
                                        mut[len(mut) // 2] ^= 0x01
                                        body = bytes(mut)
                                    elif scenario == "drop_commit" and ftype == FRAME_COMMIT:
                                        # Drop COMMIT and close socket cleanly (TCP FIN truncation)
                                        break
                                    elif scenario == "reorder_data" and ftype == FRAME_DATA:
                                        if seq_no == 2:
                                            buffered_frame = hdr + body
                                            continue
                                        if seq_no == 3 and buffered_frame is not None:
                                            dst_w.write(hdr + body)
                                            dst_w.write(buffered_frame)
                                            await dst_w.drain()
                                            buffered_frame = None
                                            continue
                                    elif scenario == "replay_data" and ftype == FRAME_DATA:
                                        if seq_no == 2:
                                            buffered_frame = hdr + body
                                        elif seq_no == 3 and buffered_frame is not None:
                                            dst_w.write(buffered_frame)
                                            await dst_w.drain()
                                            buffered_frame = None
                                            continue

                                dst_w.write(hdr + body)
                                await dst_w.drain()
                        except Exception:
                            pass
                        finally:
                            try:
                                dst_w.close()
                            except Exception:
                                pass

                    t1 = asyncio.create_task(_pipe_frames(c_rd, s_wr, direction == "push"))
                    t2 = asyncio.create_task(_pipe_frames(s_rd, c_wr, direction == "pull"))
                    await asyncio.gather(t1, t2, return_exceptions=True)

                proxy_srv = await asyncio.start_server(_mitm_handle, "127.0.0.1", 0)
                proxy_port = proxy_srv.sockets[0].getsockname()[1]

                try:
                    jobs = PeerSyncJobManager()
                    if direction == "push":
                        job = jobs.start_push("Node-B", "127.0.0.1", proxy_port, model_name, src_path, secret)
                    else:
                        job = jobs.start_pull("Node-B", "127.0.0.1", proxy_port, model_name, dir_a, secret)

                    for _ in range(160):
                        cur = jobs.get_job(job["id"])
                        if cur["status"] in ("completed", "error", "cancelled"):
                            break
                        await asyncio.sleep(0.05)

                    res = jobs.get_job(job["id"])
                    self.assertEqual(res["status"], "error", f"{direction}/{scenario} unexpectedly succeeded: {res}")
                    await asyncio.sleep(0.05)

                    # Staging .part file must never remain in destination directory
                    leftover_parts = [n for n in os.listdir(dst_dir) if ".part" in n]
                    self.assertEqual(leftover_parts, [], f"Leftover staging files on {direction}/{scenario}: {leftover_parts}")

                    if existing_content:
                        with open(dst_path, "rb") as f:
                            self.assertEqual(f.read(), existing_content, "Existing model must not be overwritten on failed sync")
                    else:
                        self.assertFalse(os.path.exists(dst_path), f"Corrupt target published on {direction}/{scenario}")
                finally:
                    proxy_srv.close()
                    await proxy_srv.wait_closed()
                    await srv_b.stop()

        async def _all_scenarios():
            for direction in ("push", "pull"):
                await _run_with_mitm(direction, "flip_mid_data", existing_content=b"GGUF_ORIGINAL_GOOD_MODEL")
                await _run_with_mitm(direction, "flip_metadata")
                await _run_with_mitm(direction, "drop_commit")
                await _run_with_mitm(direction, "reorder_data")
                await _run_with_mitm(direction, "replay_data")

        asyncio.run(_all_scenarios())

    def test_sender_toctou_and_oversized_frame_and_v1_downgrade_rejected(self):
        import json as _json
        from peer_model_sync import (
            EncryptedSyncStream,
            FRAME_DATA,
            SyncIntegrityError,
            SyncProtocolError,
            _open_authenticated_sync_channel,
            receive_and_publish_model,
            send_model_stream,
        )

        async def _scenario():
            secret = "toctou-and-downgrade-secret-01234567"
            with tempfile.TemporaryDirectory() as tmp:
                # 1. Sender TOCTOU mid-transfer mutation -> aborts before COMMIT; target preserved
                src_p = os.path.join(tmp, "SrcToctou.gguf")
                dst_dir = os.path.join(tmp, "dst")
                os.makedirs(dst_dir, exist_ok=True)
                _write_fake_gguf(src_p, b"A" * (2 * 1024 * 1024))
                existing_dst = os.path.join(dst_dir, "SrcToctou.gguf")
                with open(existing_dst, "wb") as f:
                    f.write(b"KEEP_EXISTING_INTACT")

                # Open direct TCP pair via loopback server using EncryptedSyncStream
                srv_sock = None
                srv_err = []

                async def _recv_side(rd, wr):
                    t_hash = b"\x11" * 32
                    es = EncryptedSyncStream(rd, wr, secret, t_hash, is_client=False)
                    try:
                        await receive_and_publish_model(es, "SrcToctou.gguf", dst_dir, allow_already_synced_skip=False)
                    except Exception as exc:
                        srv_err.append(exc)
                    finally:
                        await es.close()

                s = await asyncio.start_server(_recv_side, "127.0.0.1", 0)
                p = s.sockets[0].getsockname()[1]
                rd, wr = await asyncio.open_connection("127.0.0.1", p)
                cs = EncryptedSyncStream(rd, wr, secret, b"\x11" * 32, is_client=True)

                mutated_once = False

                def _mutate_mid_transfer(sent: int, _total: int):
                    nonlocal mutated_once
                    if not mutated_once and sent > 0:
                        mutated_once = True
                        with open(src_p, "r+b") as mf:
                            mf.seek(24 + (1024 * 1024) + 100)
                            mf.write(b"Z" * 16)

                with self.assertRaises(SyncIntegrityError):
                    await send_model_stream(cs, "SrcToctou.gguf", src_p, on_progress=_mutate_mid_transfer)
                await cs.close()
                s.close()
                await s.wait_closed()
                self.assertEqual([n for n in os.listdir(dst_dir) if ".part" in n], [])
                with open(existing_dst, "rb") as f:
                    self.assertEqual(f.read(), b"KEEP_EXISTING_INTACT")

                # 2. Oversized length-prefix DoS check (50 MB header rejected before reading body)
                async def _oom_recv(rd2, wr2):
                    es2 = EncryptedSyncStream(rd2, wr2, secret, b"\x22" * 32, is_client=False)
                    try:
                        await es2.recv_frame()
                    except Exception as exc:
                        srv_err.append(exc)
                    finally:
                        await es2.close()

                s2 = await asyncio.start_server(_oom_recv, "127.0.0.1", 0)
                p2 = s2.sockets[0].getsockname()[1]
                _, wr2 = await asyncio.open_connection("127.0.0.1", p2)
                wr2.write(struct.pack(">BBQI", FRAME_DATA, 0, 0, 50 * 1024 * 1024))
                await wr2.drain()
                wr2.close()
                await asyncio.sleep(0.05)
                s2.close()
                await s2.wait_closed()
                self.assertTrue(any(isinstance(e, SyncIntegrityError) for e in srv_err))

                # 3. Downgrade to legacy v1 rejected by both v2 server and v2 client
                sync_srv = PeerModelSyncServer(lambda: secret, lambda: [tmp], lambda: tmp, lambda: {"node_name": "N"})
                v2_port = await sync_srv.start("127.0.0.1", 0)
                try:
                    rd3, wr3 = await asyncio.open_connection("127.0.0.1", v2_port)
                    hello = _json.loads((await rd3.readline()).decode())
                    self.assertEqual(hello["version"], 2)
                    wr3.write(b'{"op":"manifest","client_nonce":"00000000000000000000000000000000"}\n')
                    await wr3.drain()
                    resp3 = _json.loads((await rd3.readline()).decode())
                    self.assertFalse(resp3["ok"])
                    self.assertEqual(resp3["code"], "unsupported_sync_protocol")
                    wr3.close()
                    await wr3.wait_closed()
                finally:
                    await sync_srv.stop()

                async def _legacy_v1_srv(rd4, wr4):
                    wr4.write(b'{"ok":true,"protocol":"aeromesh-sync-v1","server_nonce":"' + b"00" * 16 + b'"}\n')
                    await wr4.drain()
                    wr4.close()

                s4 = await asyncio.start_server(_legacy_v1_srv, "127.0.0.1", 0)
                p4 = s4.sockets[0].getsockname()[1]
                try:
                    with self.assertRaises(SyncProtocolError):
                        await _open_authenticated_sync_channel("127.0.0.1", p4, secret, "manifest")
                finally:
                    s4.close()
                    await s4.wait_closed()

        asyncio.run(_scenario())


if __name__ == "__main__":
    unittest.main()
