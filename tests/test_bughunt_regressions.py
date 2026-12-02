"""
Regression & edge-case tests for issues uncovered during the AeroMESH bug hunt.
Pure Python stdlib (unittest) so it runs in any environment without optional deps.
"""

import ast
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import unittest

import openai_compat as oc
import peer_model_sync as pms
import vram_planner as vp

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _pack_gguf_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


class TestVramPlannerRegressions(unittest.TestCase):
    def test_inclusive_layer_ranges_cover_every_layer_without_gaps(self):
        # 2-node heterogeneous cluster (8 GB RTX 4060 + 6 GB RTX 3060)
        nodes_2 = [
            {
                "id": "coord",
                "name": "RTX-4060",
                "role": "coordinator",
                "gpu_name": "NVIDIA GeForce RTX 4060",
                "vram_total_mb": 8192,
                "ram_total_mb": 16384,
                "ram_available_mb": 12288,
            },
            {
                "id": "worker1",
                "name": "RTX-3060",
                "role": "worker",
                "gpu_name": "NVIDIA GeForce RTX 3060",
                "vram_total_mb": 6144,
                "ram_total_mb": 16384,
                "ram_available_mb": 12288,
            },
        ]
        spec = vp.build_model_spec(
            name="Qwen2.5-14B-Instruct-Q4_K_M.gguf",
            size_bytes=int(8.99 * (1024 ** 3)),
            params_hint="14B",
            quant_hint="Q4_K_M",
        )
        plan = vp.plan_layer_split(spec, nodes_2, context_length=4096)

        # Rust parse_layer_range treats a..b as exclusive and a..=b as inclusive.
        # Every stage must emit inclusive ..= syntax so no boundary layer is dropped.
        covered = set()
        for stage in plan["stages"]:
            r = stage["layer_range"]
            self.assertIn("..=", r, f"Stage {stage['node_name']} must use inclusive '..=' syntax, got {r!r}")
            self.assertEqual(vp.validate_layer_range_arg(r), r)
            m = re.fullmatch(r"(\d+)\.\.=(\d+)", r)
            self.assertIsNotNone(m)
            lo, hi = int(m.group(1)), int(m.group(2))
            self.assertEqual(lo, stage["layer_start"])
            self.assertEqual(hi, stage["layer_end"])
            for layer_idx in range(lo, hi + 1):
                self.assertNotIn(layer_idx, covered, f"Duplicate layer {layer_idx}")
                covered.add(layer_idx)

        self.assertEqual(covered, set(range(48)))
        self.assertIn("..=", plan["coordinator_layers"])
        self.assertTrue(len(plan["worker_layers"]) >= 1)
        for worker_info in plan["worker_layers"]:
            self.assertIn("..=", worker_info["layer_range"])

    def test_inclusive_layer_ranges_three_node_cluster(self):
        nodes_3 = [
            {"id": "n0", "name": "Coord-12G", "role": "coordinator", "gpu_name": "RTX 4070", "vram_total_mb": 12288, "ram_total_mb": 32768, "ram_available_mb": 24000},
            {"id": "n1", "name": "Work-8G", "role": "worker", "gpu_name": "RTX 4060", "vram_total_mb": 8192, "ram_total_mb": 16384, "ram_available_mb": 12000},
            {"id": "n2", "name": "Work-6G", "role": "worker", "gpu_name": "RTX 3060", "vram_total_mb": 6144, "ram_total_mb": 16384, "ram_available_mb": 12000},
        ]
        spec = vp.build_model_spec(
            name="Qwen2.5-32B-Instruct-Q4_K_M.gguf",
            size_bytes=int(19.85 * (1024 ** 3)),
            params_hint="32B",
            quant_hint="Q4_K_M",
        )
        plan = vp.plan_layer_split(spec, nodes_3, context_length=8192)
        covered = set()
        for stage in plan["stages"]:
            m = re.fullmatch(r"(\d+)\.\.=(\d+)", stage["layer_range"])
            self.assertIsNotNone(m, f"Expected inclusive range, got {stage['layer_range']!r}")
            for i in range(int(m.group(1)), int(m.group(2)) + 1):
                covered.add(i)
        self.assertEqual(covered, set(range(64)))

    def test_malformed_gguf_huge_string_and_array_lengths_do_not_overflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Direct STRING KV with absurd 2^62 byte length
            bad_str_path = os.path.join(tmp, "bad_str.gguf")
            with open(bad_str_path, "wb") as f:
                f.write(b"GGUF")
                f.write(struct.pack("<IQQ", 3, 10, 1))
                f.write(_pack_gguf_string("general.description"))
                f.write(struct.pack("<I", 8))  # GGUF_TYPE_STRING
                f.write(struct.pack("<Q", (1 << 62)))  # Malicious length
            self.assertIsNone(vp.read_gguf_architecture(bad_str_path))

            # 2) ARRAY of STRINGs with an element claiming 2^60 byte length
            bad_arr_path = os.path.join(tmp, "bad_arr.gguf")
            with open(bad_arr_path, "wb") as f:
                f.write(b"GGUF")
                f.write(struct.pack("<IQQ", 3, 10, 1))
                f.write(_pack_gguf_string("tokenizer.ggml.tokens"))
                f.write(struct.pack("<I", 9))  # GGUF_TYPE_ARRAY
                f.write(struct.pack("<IQ", 8, 1))  # elem_type=STRING, count=1
                f.write(struct.pack("<Q", (1 << 60)))  # Malicious element length
            self.assertIsNone(vp.read_gguf_architecture(bad_arr_path))


class TestOpenAICompatRegressions(unittest.TestCase):
    def test_load_and_save_server_config_honors_bind_host_without_lan_exposed(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "server_config.json")
            # Write config containing bind_host="0.0.0.0" without explicit lan_exposed
            with open(p, "w", encoding="utf-8") as f:
                json.dump({"n_ctx": 8192, "ngl": 24, "bind_host": "0.0.0.0"}, f)

            loaded = oc.load_server_config_file(p)
            self.assertEqual(loaded["n_ctx"], 8192)
            self.assertEqual(loaded["ngl"], 24)
            self.assertTrue(loaded["lan_exposed"])
            self.assertEqual(loaded["bind_host"], "0.0.0.0")

            # save_server_config_file with bind_host="0.0.0.0" and no lan_exposed
            saved = oc.save_server_config_file(p, {"n_ctx": 16384, "ngl": -1, "bind_host": "0.0.0.0"})
            self.assertTrue(saved["lan_exposed"])
            self.assertEqual(saved["bind_host"], "0.0.0.0")

            # Explicit bind_host="127.0.0.1" overrides lan_exposed=True safely
            saved_local = oc.save_server_config_file(p, {"n_ctx": 4096, "ngl": -1, "lan_exposed": True, "bind_host": "127.0.0.1"})
            self.assertFalse(saved_local["lan_exposed"])
            self.assertEqual(saved_local["bind_host"], "127.0.0.1")

    def test_tool_calling_edge_cases(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Weather lookup",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_time",
                    "description": "Time lookup",
                    "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}},
                },
            },
        ]

        # 1) tool_choice == "none" disables tools completely
        _, meta_none = oc.prepare_openai_request({
            "model": "test.gguf",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": tools,
            "tool_choice": "none",
        })
        self.assertFalse(meta_none["tools_enabled"])
        resp_none = oc.transform_completion_response(
            {"choices": [{"index": 0, "message": {"role": "assistant", "content": '<tool_call>{"name":"get_weather","arguments":{}}</tool_call>'}, "finish_reason": "stop"}]},
            meta_none,
        )
        self.assertEqual(resp_none["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("tool_calls", resp_none["choices"][0]["message"])

        # 2) Parallel tool calls + disallowed hallucinated tool filtered + malformed JSON skipped
        _, meta_auto = oc.prepare_openai_request({
            "model": "test.gguf",
            "messages": [{"role": "user", "content": "Weather & time"}],
            "tools": tools,
            "tool_choice": "auto",
        })
        mixed_output = (
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>\n'
            '<tool_call>{"name": "rm_rf_evil", "arguments": {}}</tool_call>\n'
            '<tool_call>{not valid json</tool_call>\n'
            '<tool_call>{"name": "get_time", "arguments": {"tz": "UTC"}}</tool_call>'
        )
        resp_mixed = oc.transform_completion_response(
            {"choices": [{"index": 0, "message": {"role": "assistant", "content": mixed_output}, "finish_reason": "stop"}]},
            meta_auto,
        )
        tcs = resp_mixed["choices"][0]["message"]["tool_calls"]
        self.assertEqual([t["function"]["name"] for t in tcs], ["get_weather", "get_time"])
        self.assertEqual(resp_mixed["choices"][0]["finish_reason"], "tool_calls")

        # 3) Forced function tool_choice and required directive
        up_req, _ = oc.prepare_openai_request({
            "model": "test.gguf",
            "messages": [{"role": "user", "content": "Do it"}],
            "tools": tools,
            "tool_choice": "required",
        })
        self.assertIn("MUST invoke at least one", up_req["messages"][0]["content"])

        up_forced, _ = oc.prepare_openai_request({
            "model": "test.gguf",
            "messages": [{"role": "user", "content": "Time please"}],
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": "get_time"}},
        })
        self.assertIn('You MUST call the function "get_time"', up_forced["messages"][0]["content"])

        # 4) json_schema mode unwraps markdown fences cleanly
        _, meta_schema = oc.prepare_openai_request({
            "model": "test.gguf",
            "messages": [{"role": "user", "content": "Return status"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "status_obj",
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
                },
            },
        })
        self.assertEqual(meta_schema["json_mode"], "json_schema")
        resp_json = oc.transform_completion_response(
            {"choices": [{"index": 0, "message": {"role": "assistant", "content": "```json\n{\"ok\": true}\n```"}, "finish_reason": "stop"}]},
            meta_schema,
        )
        self.assertEqual(json.loads(resp_json["choices"][0]["message"]["content"]), {"ok": True})


class TestPeerModelSyncIPv6Regressions(unittest.TestCase):
    def test_ipv6_hosts_and_bracketed_endpoints(self):
        # Valid IPv6 loopback and ULA (e.g. Tailscale / local IPv6)
        self.assertEqual(pms.validate_peer_host("[::1]:50054"), ("::1", 50054))
        self.assertEqual(pms.validate_peer_host("::1"), ("::1", 50054))
        self.assertEqual(pms.validate_peer_host("[fd7a:115c:a1e0::1]:50055"), ("fd7a:115c:a1e0::1", 50055))
        self.assertEqual(pms.validate_peer_host("fd7a:115c:a1e0::1"), ("fd7a:115c:a1e0::1", 50054))

        self.assertEqual(pms.extract_host_from_endpoint("[fd7a:115c:a1e0::1]:50052"), "fd7a:115c:a1e0::1")
        self.assertEqual(pms.extract_host_from_endpoint("http://[::1]:50052"), "::1")
        self.assertEqual(pms.extract_host_from_endpoint("100.64.0.29:50052"), "100.64.0.29")

        # Forbidden IPv6 link-local, unspecified, multicast, and low port
        for bad in (
            "[fe80::1]:50054",
            "fe80::1",
            "[::]:50054",
            "::",
            "[ff02::1]:50054",
            "ff02::1",
            "[::1]:80",
            "[::1]:abc",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                pms.validate_peer_host(bad)


class TestStaticCodebaseInvariants(unittest.TestCase):
    def _read(self, rel_path: str) -> str:
        with open(os.path.join(REPO_ROOT, rel_path), "r", encoding="utf-8") as f:
            return f.read()

    def test_rust_pipeline_does_not_hardcode_4096_ctx_and_honors_ngl(self):
        src = self._read("crates/aeromesh-engine/src/pipeline.rs")
        self.assertIsNone(
            re.search(r"LlamaPipelineInstance::open\([^;]*,\s*4096\s*\)", src),
            "pipeline.rs must pass 0 (not 4096) to LlamaPipelineInstance::open so AEROMESH_N_CTX is honored",
        )
        self.assertIn("resolve_runtime_ngl", src)
        self.assertIn("AEROMESH_NGL", src)

        cli_src = self._read("crates/aeromesh-cli/src/main.rs")
        self.assertIn('std::env::set_var("AEROMESH_NGL"', cli_src)

    def test_rust_server_test_compiles_struct_and_supports_tool_and_json_fixes(self):
        src = self._read("crates/aeromesh-engine/src/server.rs")
        # Verify test_handle_chat_abort_endpoint initializes last_rtt_ms
        idx = src.find("fn test_handle_chat_abort_endpoint")
        self.assertGreater(idx, 0)
        self.assertIn("last_rtt_ms: None", src[idx:])
        self.assertIn("strip_json_code_fence", src)
        self.assertIn("allowed_tool_names", src)

    def test_app_py_uses_bounded_json_reader_and_no_raw_request_json(self):
        src = self._read("app.py")
        # Ensure app.py parses cleanly with Python AST
        ast.parse(src)
        # Only _read_json_body itself should read raw bytes; no route should call await request.json() directly
        self.assertFalse("await request.json()" in src, "Raw await request.json() should not appear in app.py")
        self.assertIn("AEROMESH_UI_PORT", src)
        self.assertIn("ip_obj.is_link_local", src)

    def test_frontend_js_has_no_blocking_alert_or_confirm(self):
        for rel in (
            "static/js/app.js",
            "static/js/dev_server.js",
            "static/js/model_hub.js",
            "static/js/cluster_pair.js",
            "static/js/liquid_mesh.js",
        ):
            src = self._read(rel)
            self.assertIsNone(
                re.search(r"\b(?:window\.)?(?:alert|confirm)\s*\(", src),
                f"Blocking alert()/confirm() found in {rel}",
            )

    def test_stock_rpc_mode_enforces_trusted_bind_and_network_policy(self):
        start_ps1 = self._read("start.ps1")
        self.assertNotIn("-H 0.0.0.0", start_ps1)
        self.assertIn("Resolve-StockRpcBind", start_ps1)

        cli_src = self._read("crates/aeromesh-cli/src/main.rs")
        self.assertIn("resolve_worker_bind_addr", cli_src)
        self.assertIn("validate_stock_rpc_bind", cli_src)
        self.assertIn("spawn_rpc_worker_with_policy", cli_src)
        self.assertNotRegex(
            cli_src,
            r'Worker\s*\{[\s\S]*?#\[arg\(long,\s*default_value\s*=\s*"0\.0\.0\.0"\)\]\s*host:',
        )

        proc_src = self._read("crates/aeromesh-engine/src/process.rs")
        self.assertIn("pub fn validate_stock_rpc_bind(", proc_src)
        self.assertIn("validate_stock_rpc_bind(host, port, policy)", proc_src)

    def test_key_rotation_coordination_and_live_revocation_invariants(self):
        sc_src = self._read("crates/aeromesh-core/src/secure_channel.rs")
        self.assertIn("pub struct ClusterKeyState", sc_src)
        self.assertIn("pub async fn rotate_and_drain", sc_src)

        pipe_src = self._read("crates/aeromesh-engine/src/pipeline.rs")
        self.assertIn("accept_with_key_state", pipe_src)
        self.assertIn("read_activation_with_epoch", pipe_src)
        self.assertIn("execute_supervisor_rotation", pipe_src)

        srv_src = self._read("crates/aeromesh-engine/src/server.rs")
        self.assertIn('"/internal/rotate-cluster-key"', srv_src)

        pair_src = self._read("crates/aeromesh-cli/src/pairing.rs")
        self.assertIn("ManagedWorkerCoordinator", pair_src)
        self.assertIn("dispatch_supervisor_rotation", pair_src)

        js_src = self._read("static/js/cluster_pair.js")
        self.assertIn("partial_manual_action_required", js_src)
        self.assertIn("Key rotation incomplete", js_src)


class TestStockRpcPowerShellPolicy(unittest.TestCase):
    def _run_ps_policy(self, body: str) -> subprocess.CompletedProcess:
        ps = shutil.which("powershell.exe") or shutil.which("pwsh")
        if not ps:
            self.skipTest("PowerShell not available")
        start_ps1 = os.path.join(REPO_ROOT, "start.ps1").replace("'", "''")
        script = f"""
$ErrorActionPreference = 'Stop'
$tokens = $null
$errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile('{start_ps1}', [ref]$tokens, [ref]$errors)
if ($errors -and $errors.Count -gt 0) {{
    throw "PowerShell parse errors: $($errors | Out-String)"
}}
$wanted = @(
    'Test-IsTailscaleAddress',
    'Test-IsPrivateOrOverlayAddress',
    'Resolve-StockRpcAllowedPeers',
    'Test-NetshPortMatch',
    'ConvertFrom-NetshFirewallOutput',
    'Resolve-StockRpcBind'
)
foreach ($fn in $ast.FindAll({{ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and ($wanted -contains $n.Name) }}, $true)) {{
    Invoke-Expression $fn.Extent.Text
}}
{body}
"""
        return subprocess.run(
            [ps, "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=20,
        )

    def test_powershell_stock_rpc_policy_enforces_explicit_bind_and_restrictions(self):
        probe = r"""
$def = Resolve-StockRpcBind -RequestedBind "" -Port 50052
if ($def -ne "127.0.0.1") { throw "Expected 127.0.0.1 default, got $def" }

$loop6 = Resolve-StockRpcBind -RequestedBind "::1" -Port 50052
if ($loop6 -ne "::1") { throw "Expected ::1, got $loop6" }

foreach ($bad in @("0.0.0.0", "::", "[::]", "*", "worker.local")) {
    $threw = $false
    try { Resolve-StockRpcBind -RequestedBind $bad -Port 50052 -AllowRemote -AllowedPeersRaw "100.64.0.10" -ActiveTailscaleIP "100.88.10.5" -FirewallStatus "RestrictedScopedAllow" | Out-Null } catch { $threw = $true }
    if (-not $threw) { throw "Wildcard/hostname '$bad' must be rejected" }
}

# Unauthenticated remote opt-in missing -> fail
$threw = $false
try { Resolve-StockRpcBind -RequestedBind "100.88.10.5" -Port 50052 -AllowedPeersRaw "100.64.0.10" -ActiveTailscaleIP "100.88.10.5" -FirewallStatus "NoBroadAllow" | Out-Null } catch { $threw = $true }
if (-not $threw) { throw "Missing -AllowRemote must be rejected" }

# Wildcard allowed peers -> fail
foreach ($badPeer in @("", "*", "0.0.0.0/0", "::/0", "LocalSubnet")) {
    $threw = $false
    try { Resolve-StockRpcBind -RequestedBind "100.88.10.5" -Port 50052 -AllowRemote -AllowedPeersRaw $badPeer -ActiveTailscaleIP "100.88.10.5" -FirewallStatus "NoBroadAllow" | Out-Null } catch { $threw = $true }
    if (-not $threw) { throw "Wildcard peer '$badPeer' must be rejected" }
}

# Broad firewall rule -> fail even on Tailscale
$broadFw = @"
Rule Name: Broad RPC
Enabled: Yes
Direction: In
RemoteIP: Any
Protocol: TCP
LocalPort: 50052
Action: Allow
"@
$broadStatus = ConvertFrom-NetshFirewallOutput -NetshOutput $broadFw -TargetPort 50052
if ($broadStatus -ne "BroadAllowExposed") { throw "Expected BroadAllowExposed, got $broadStatus" }
$threw = $false
try { Resolve-StockRpcBind -RequestedBind "100.88.10.5" -Port 50052 -AllowRemote -AllowedPeersRaw "100.64.0.10" -ActiveTailscaleIP "100.88.10.5" -FirewallStatus $broadStatus | Out-Null } catch { $threw = $true }
if (-not $threw) { throw "BroadAllowExposed must fail closed" }

# Tailscale verified + NoBroadAllow + explicit peer -> pass
$tsOk = Resolve-StockRpcBind -RequestedBind "100.88.10.5" -Port 50052 -AllowRemote -AllowedPeersRaw "100.64.0.10" -ActiveTailscaleIP "100.88.10.5" -FirewallStatus "NoBroadAllow"
if ($tsOk -ne "100.88.10.5") { throw "Expected 100.88.10.5, got $tsOk" }

# Private LAN without scoped firewall rule -> fail; with scoped rule -> pass
$threw = $false
try { Resolve-StockRpcBind -RequestedBind "192.168.1.20" -Port 50052 -AllowRemote -AllowedPeersRaw "192.168.1.50" -FirewallStatus "NoBroadAllow" | Out-Null } catch { $threw = $true }
if (-not $threw) { throw "LAN IP without scoped firewall rule must fail closed" }

$scopedFw = @"
Rule Name: Scoped RPC
Enabled: Yes
Direction: In
RemoteIP: 192.168.1.50/32
Protocol: TCP
LocalPort: 50052
Action: Allow
"@
$scopedStatus = ConvertFrom-NetshFirewallOutput -NetshOutput $scopedFw -TargetPort 50052
if ($scopedStatus -ne "RestrictedScopedAllow") { throw "Expected RestrictedScopedAllow, got $scopedStatus" }
$lanOk = Resolve-StockRpcBind -RequestedBind "192.168.1.20" -Port 50052 -AllowRemote -AllowedPeersRaw "192.168.1.50" -FirewallStatus $scopedStatus
if ($lanOk -ne "192.168.1.20") { throw "Expected 192.168.1.20, got $lanOk" }

# Public IP always rejected
$threw = $false
try { Resolve-StockRpcBind -RequestedBind "8.8.8.8" -Port 50052 -AllowRemote -AllowedPeersRaw "192.168.1.50" -FirewallStatus "RestrictedScopedAllow" | Out-Null } catch { $threw = $true }
if (-not $threw) { throw "Public IP must be rejected" }

Write-Output "POWERSHELL_STOCK_RPC_POLICY_OK"
"""
        res = self._run_ps_policy(probe)
        self.assertEqual(res.returncode, 0, f"stderr={res.stderr}\nstdout={res.stdout}")
        self.assertIn("POWERSHELL_STOCK_RPC_POLICY_OK", res.stdout)


class Lead5PairingPakeRegressionTests(unittest.TestCase):
    def test_rfc9382_kat_and_shared_golden_vector(self):
        from pathlib import Path
        import hashlib
        import pairing_pake as pp

        fixture_path = Path(REPO_ROOT) / "tests" / "fixtures" / "pairing_pake_vectors.json"
        self.assertTrue(fixture_path.is_file(), f"Missing fixture: {fixture_path}")
        doc = json.loads(fixture_path.read_text(encoding="utf-8"))

        # 1. RFC 9382 Appendix B P256-SHA256-HKDF-HMAC KAT
        rfc = doc["rfc9382_p256"]
        w = int(rfc["w_hex"], 16)
        x = int(rfc["x_hex"], 16)
        y = int(rfc["y_hex"], 16)
        p_a = pp.encode_uncompressed_point(
            pp._point_add(pp._scalar_mul(x, pp.P256_G), pp._scalar_mul(w, pp.P256_M))
        )
        p_b = pp.encode_uncompressed_point(
            pp._point_add(pp._scalar_mul(y, pp.P256_G), pp._scalar_mul(w, pp.P256_N_BLIND))
        )
        self.assertEqual(p_a.hex(), rfc["pa_hex"])
        self.assertEqual(p_b.hex(), rfc["pb_hex"])

        unblinded = pp._point_add(
            pp.validate_uncompressed_point(p_b),
            pp._point_neg(pp._scalar_mul(w, pp.P256_N_BLIND)),
        )
        k_bytes = pp.encode_uncompressed_point(pp._scalar_mul(x, unblinded))
        self.assertEqual(k_bytes.hex(), rfc["k_hex"])

        tt = pp.build_spake2_transcript(
            rfc["id_a"].encode("utf-8"),
            rfc["id_b"].encode("utf-8"),
            p_a,
            p_b,
            k_bytes,
            bytes.fromhex(rfc["w_hex"]),
        )
        self.assertEqual(hashlib.sha256(tt).hexdigest(), rfc["tt_sha256_hex"])
        keys = pp.derive_rfc9382_confirmation(tt)
        self.assertEqual(keys["ke"].hex(), rfc["ke_hex"])
        self.assertEqual(keys["ka"].hex(), rfc["ka_hex"])
        self.assertEqual(keys["kc_a"].hex(), rfc["kc_a_hex"])
        self.assertEqual(keys["kc_b"].hex(), rfc["kc_b_hex"])
        self.assertEqual(keys["confirm_a"].hex(), rfc["confirm_a_hex"])
        self.assertEqual(keys["confirm_b"].hex(), rfc["confirm_b_hex"])

        # 2. Deterministic AeroMESH v2 golden vector (matches pairing_pake.rs KAT)
        g = doc["aeromesh_pair_v2_golden"]
        w_pin = pp.pin_to_scalar(g["pin"])
        self.assertEqual(w_pin.to_bytes(32, "big").hex(), g["w_scalar_hex"])
        host = pp.Spake2HostSession(
            g["host_id"], g["session_id"], w_scalar=w_pin, y_scalar=int(g["y_scalar_hex"], 16)
        )
        joiner = pp.Spake2JoinerSession(
            g["joiner_id"], w_scalar=w_pin, x_scalar=int(g["x_scalar_hex"], 16)
        )
        pb_wire = host.public_message_bytes()
        self.assertEqual(pb_wire.hex(), g["pb_hex"])
        pa_wire, confirm_j = joiner.start(g["host_id"], g["session_id"], pb_wire)
        self.assertEqual(pa_wire.hex(), g["pa_hex"])
        self.assertEqual(confirm_j.hex(), g["confirm_joiner_hex"])
        confirm_h, used_nonce, ct = host.finish_and_seal(
            g["joiner_id"],
            pa_wire,
            confirm_j,
            g["payload_utf8"].encode("utf-8"),
            nonce=bytes.fromhex(g["nonce_hex"]),
        )
        self.assertEqual(confirm_h.hex(), g["confirm_host_hex"])
        self.assertEqual(ct.hex(), g["ciphertext_hex"])
        self.assertEqual(
            joiner.verify_and_decrypt(confirm_h, used_nonce, ct).decode("utf-8"),
            g["payload_utf8"],
        )

    def test_offline_verifier_resistance_and_tamper_detection(self):
        import pairing_pake as pp

        # Capture a full legitimate wire trace without saving ephemeral scalars x or y.
        pin = "482915"
        host_id = "host-pc"
        joiner_id = "joiner-pc"
        session_id = "feedfacecafebeef"
        secret_msg = b'{"worker_secret":"supersecretclusterkey0123456789"}'

        host = pp.Spake2HostSession(host_id, session_id, pin)
        joiner = pp.Spake2JoinerSession(joiner_id, pin)
        pb = host.public_message_bytes()
        pa, confirm_joiner = joiner.start(host_id, session_id, pb)
        confirm_host, nonce, ct = host.finish_and_seal(joiner_id, pa, confirm_joiner, secret_msg)
        self.assertEqual(joiner.verify_and_decrypt(confirm_host, nonce, ct), secret_msg)

        # Offline attacker model: attacker knows (host_id, joiner_id, session_id, pb, pa,
        # confirm_joiner, confirm_host, nonce, ct) and guesses candidate PINs (even the TRUE pin!)
        # without knowing ephemeral x or y. Using pA or pB alone cannot yield K = x*y*G.
        for candidate_pin in ("000000", "123456", pin):
            w_cand = pp.pin_to_scalar(candidate_pin)
            # Best an offline attacker can construct from public points without x or y
            pseudo_k = pp._point_add(
                pp.validate_uncompressed_point(pa),
                pp._point_neg(pp._scalar_mul(w_cand, pp.P256_M)),
            )
            tt_guess = pp.build_spake2_transcript(
                joiner_id.encode("utf-8"),
                host_id.encode("utf-8"),
                pa,
                pb,
                pp.encode_uncompressed_point(pseudo_k),
                w_cand.to_bytes(32, "big"),
            )
            mat_guess = pp._derive_session_material(tt_guess, session_id.encode("utf-8"))
            self.assertNotEqual(mat_guess["confirm_joiner"], confirm_joiner)
            self.assertNotEqual(mat_guess["confirm_host"], confirm_host)
            with self.assertRaises(pp.PakeError):
                pp.chacha20_poly1305_open(mat_guess["payload_aead_key"], nonce, mat_guess["aad"], ct)

        # Point validation and tampering checks
        self.assertRaises(pp.PakeError, pp.validate_uncompressed_point, b"\x04" + b"\x00" * 64)
        bad_g = bytearray(pp.encode_uncompressed_point(pp.P256_G))
        bad_g[-1] ^= 0x01
        self.assertRaises(pp.PakeError, pp.validate_uncompressed_point, bytes(bad_g))

        # Bit-flip confirm_host BEFORE decryption triggers host_auth_failed
        h2 = pp.Spake2HostSession(host_id, session_id, pin)
        j2 = pp.Spake2JoinerSession(joiner_id, pin)
        pa2, cj2 = j2.start(host_id, session_id, h2.public_message_bytes())
        ch2, n2, ct2 = h2.finish_and_seal(joiner_id, pa2, cj2, secret_msg)
        flipped_ch = bytes([ch2[0] ^ 0x80]) + ch2[1:]
        with self.assertRaises(pp.PakeError) as ctx:
            j2.verify_and_decrypt(flipped_ch, n2, ct2)
        self.assertEqual(ctx.exception.code, "host_auth_failed")

        # Ephemeral freshness: two sessions with same PIN must yield different pB
        h_a = pp.Spake2HostSession(host_id, "s1", pin)
        h_b = pp.Spake2HostSession(host_id, "s1", pin)
        self.assertNotEqual(h_a.public_message_bytes(), h_b.public_message_bytes())

    def test_rust_and_python_legacy_v1_kdf_removed(self):
        from pathlib import Path
        root = Path(REPO_ROOT)
        app_src = (root / "app.py").read_text(encoding="utf-8")
        pairing_rs_src = (root / "crates" / "aeromesh-cli" / "src" / "pairing.rs").read_text(encoding="utf-8")
        pake_rs_src = (root / "crates" / "aeromesh-core" / "src" / "pairing_pake.rs").read_text(encoding="utf-8")

        self.assertNotIn("_derive_pair_session_keys", app_src)
        self.assertNotIn("aeromesh-pair-v1-enc", app_src)
        self.assertNotIn("aeromesh-pair-v1-enc", pairing_rs_src)
        self.assertIn("Spake2HostSession", pairing_rs_src)
        self.assertIn("Spake2JoinerSession", pairing_rs_src)
        self.assertIn("validate_uncompressed_point", pake_rs_src)
        self.assertIn("ConstantTimeEq", pake_rs_src)
        self.assertIn("Zeroize", pake_rs_src)
        self.assertIn("aeromesh-pairing-v2-payload-aead", pake_rs_src)


class Lead6ModelSyncAeadRegressionTests(unittest.TestCase):
    def test_sampled_fingerprint_and_v1_sync_removed(self):
        from pathlib import Path
        root = Path(REPO_ROOT)
        sync_src = (root / "peer_model_sync.py").read_text(encoding="utf-8")
        app_src = (root / "app.py").read_text(encoding="utf-8")

        self.assertNotIn("aeromesh-gguf-fp-v1:", sync_src)
        self.assertNotIn("aeromesh-sync-v1", sync_src)
        self.assertNotIn("aeromesh-sync-v1", app_src)
        self.assertIn("aeromesh-sync-v2", sync_src)
        self.assertIn("class EncryptedSyncStream", sync_src)
        self.assertIn("def compute_file_sha256", sync_src)
        self.assertIn("async def receive_and_publish_model", sync_src)
        self.assertIn("is_slice_filename", app_src)


class Lead7RelayHopAuthRegressionTests(unittest.TestCase):
    def test_hop_v2_authenticated_channel_and_unified_pipeline_wiring(self):
        from pathlib import Path
        root = Path(REPO_ROOT)
        activation_rs = (root / "crates" / "aeromesh-core" / "src" / "activation.rs").read_text(encoding="utf-8")
        secure_rs = (root / "crates" / "aeromesh-core" / "src" / "secure_channel.rs").read_text(encoding="utf-8")
        transport_rs = (root / "crates" / "aeromesh-core" / "src" / "transport.rs").read_text(encoding="utf-8")
        tailscale_rs = (root / "crates" / "aeromesh-core" / "src" / "tailscale.rs").read_text(encoding="utf-8")
        pipeline_rs = (root / "crates" / "aeromesh-engine" / "src" / "pipeline.rs").read_text(encoding="utf-8")
        desktop_rs = (root / "crates" / "aeromesh-cli" / "src" / "bin" / "aeromesh_desktop.rs").read_text(encoding="utf-8")
        cli_rs = (root / "crates" / "aeromesh-cli" / "src" / "main.rs").read_text(encoding="utf-8")

        # Protocol schema & strict <peer_id>@<ip:port> parser
        self.assertIn("HOP_PROTOCOL_VERSION", activation_rs)
        self.assertIn("pub fn parse_hop_spec", activation_rs)
        self.assertIn("pub fn format_hop_spec", activation_rs)
        self.assertIn("expected_responder_peer_id", activation_rs)
        self.assertIn("responder_proof", activation_rs)

        # Destination-bound HMAC proofs with role domain separation + constant-time eq + per-hop rekey
        self.assertIn("struct HopAuthContext", secure_rs)
        self.assertIn("aeromesh-hop-v2-init|", secure_rs)
        self.assertIn("aeromesh-hop-v2-resp|", secure_rs)
        self.assertIn("ConstantTimeEq", secure_rs)
        self.assertIn("fn rekey_for_hop", secure_rs)

        # Sealed AuthenticatedHopChannel & Tailscale overlay validation
        self.assertIn("pub struct AuthenticatedHopChannel", transport_rs)
        self.assertIn("pub async fn establish_verified", transport_rs)
        self.assertIn("Hop(AuthenticatedHopChannel)", transport_rs)
        self.assertIn("pub async fn resolve_and_validate_hop_addr", tailscale_rs)
        self.assertIn("AEROMESH_PIPELINE_OVERLAY_ONLY", tailscale_rs)

        # Unified pipeline helper for coordinator + intermediate relays, zero raw SecureTcpChannel relay field
        self.assertIn("async fn connect_authenticated_next_hop", pipeline_rs)
        self.assertGreaterEqual(pipeline_rs.count("connect_authenticated_next_hop("), 3)
        self.assertIn("downstream_peer_auth_failed", pipeline_rs)
        self.assertIn("Option<AuthenticatedHopChannel>", pipeline_rs)
        self.assertNotIn("downstream_channel: Option<SecureTcpChannel>", pipeline_rs)
        self.assertIn("test_relay_rejects_spoofed_reflection_misrouted_and_stale_key_zero_bytes_forwarded", pipeline_rs)
        self.assertIn("test_valid_3hop_authenticated_relay_and_mid_relay_key_rotation_teardown", pipeline_rs)

        # Control-plane provenance wiring in Rust CLI & Desktop
        self.assertIn("parse_cli_peer_hops", cli_rs)
        self.assertIn("load_paired_peers", desktop_rs)
        self.assertIn("AEROMESH_PEER_ID", desktop_rs)


if __name__ == "__main__":
    unittest.main()
