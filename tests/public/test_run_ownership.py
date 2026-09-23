"""Offline checks for exclusive dispatch, run ownership and output status."""
from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing
import threading

import pytest

from cgs import __version__
from cgs.cli import main
from cgs.locking import exclusive_file_lock
from cgs.providers import RecordedClient, ReplayClient, UnresolvedCall, normalize_usage


def _hold_lock(path, connection):
    with exclusive_file_lock(path):
        connection.send("owned")
        connection.recv()
    connection.close()


def test_process_lock_blocks_contender_and_releases_on_exit(tmp_path):
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    path = tmp_path / "run.lock"
    worker = context.Process(target=_hold_lock, args=(str(path), child))
    worker.start()
    try:
        assert parent.poll(10), "lock owner did not start"
        assert parent.recv() == "owned"
        with pytest.raises(ValueError, match="Another run"):
            with exclusive_file_lock(path):
                pytest.fail("a second process acquired the same lock")
        worker.terminate()
        worker.join(10)
        assert not worker.is_alive()
        # An interrupted process does not leave a stale owned lock.
        with exclusive_file_lock(path):
            assert path.exists()
    finally:
        if worker.is_alive():
            worker.terminate()
        worker.join(10)
        parent.close()
        child.close()


def test_cli_run_lock_blocks_before_provider_construction(tmp_path, monkeypatch, capsys):
    from cgs import cli

    output = tmp_path / "result.json"
    def forbidden(args):
        pytest.fail("provider path must not run without output ownership")
    monkeypatch.setattr(cli, "_segment", forbidden)
    with exclusive_file_lock(output.with_name(output.name + ".lock")):
        assert main(["segment", "--input", "unused.json", "--output", str(output)]) == 2
    assert "Another run" in capsys.readouterr().err


def test_shared_receipt_slot_dispatches_only_once(tmp_path, monkeypatch):
    from cgs import providers

    barrier = threading.Barrier(2)
    reserve = providers._reserve_intent
    sends = []
    def aligned_reservation(path, record):
        barrier.wait(timeout=10)
        return reserve(path, record)
    monkeypatch.setattr(providers, "_reserve_intent", aligned_reservation)
    class Client(RecordedClient):
        provider = "replay"
        def _payload(self, prompt, temperature, response_schema=None):
            return {"prompt": prompt}
        def _send(self, payload):
            sends.append(payload)
            return {"text": '{"ok":true}', "usage": normalize_usage("openai", {
                "prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12,
            })}
    clients = [Client("synthetic", receipt_dir=tmp_path) for _ in range(2)]
    def invoke(client):
        try:
            return client.generate("same prompt")
        except UnresolvedCall:
            return "blocked"
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(invoke, clients))
    assert results.count("blocked") == 1
    assert {"ok": True} in results
    assert len(sends) == 1
    assert len(list(tmp_path.glob("call_000000.json"))) == 1
    saved = json.loads((tmp_path / "call_000000.json").read_text())
    assert saved["usage"]["input_tokens"] == 10
    # A new owner can replay the confirmed receipt without dispatching.
    assert Client("synthetic", receipt_dir=tmp_path).generate("same prompt") == {"ok": True}
    assert len(sends) == 1


@pytest.mark.parametrize("finish_reason", ["length", "MAX_TOKENS", "max_output_tokens"])
def test_output_limit_is_recorded_without_hidden_extra_calls(finish_reason):
    client = ReplayClient([{
        "text": '[{"start_sentence":0}, {"start_sentence":8',
        "finish_reason": finish_reason,
        "usage": normalize_usage("openai", {"prompt_tokens": 10, "completion_tokens": 20}),
    }], parser="oss")
    # The partial response is retained, but it cannot be mistaken for success.
    assert client.generate("synthetic") == {"start_sentence": 0}
    assert len(client.calls) == 1
    assert "Output truncated" in client.calls[0]["generation_error"]
    assert client.calls[0]["usage"]["output_tokens"] == 20


def test_cli_version_uses_package_version(capsys):
    with pytest.raises(SystemExit) as stopped:
        main(["--version"])
    assert stopped.value.code == 0
    assert capsys.readouterr().out.strip() == f"cgs {__version__}"


def test_different_output_extensions_share_checkpoint_ownership(tmp_path, monkeypatch):
    from cgs import cli

    args = cli.parser().parse_args([
        "experiment", "--input", "unused.json", "--responses", "unused-responses.json",
        "--output", str(tmp_path / "run.json"),
    ])
    def forbidden(args):
        pytest.fail("shared checkpoints must have one owner before input/inference")
    monkeypatch.setattr(cli, "_experiment", forbidden)
    with cli._run_ownership(args):
        assert cli.main([
            "experiment", "--input", "unused.json", "--responses", "unused-responses.json",
            "--output", str(tmp_path / "run.jsonl"),
        ]) == 2


@pytest.mark.parametrize("command", ["segment", "experiment"])
def test_output_symlink_owns_sidecars_under_written_name(tmp_path, monkeypatch, command):
    from cgs import cli

    alias = tmp_path / "alias.json"
    alias.symlink_to(tmp_path / "target.json")
    args = cli.parser().parse_args([
        command, "--input", "unused.json", "--output", str(alias),
    ])
    def forbidden(args):
        pytest.fail("shared sidecars must be locked before provider construction")
    monkeypatch.setattr(cli, "_" + command, forbidden)
    with cli._run_ownership(args):
        assert cli.main([
            command, "--input", "unused.json", "--output", str(tmp_path / "alias.jsonl"),
        ]) == 2
