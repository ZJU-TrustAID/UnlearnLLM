from pathlib import Path
from runpy import run_path


def test_update_origin(monkeypatch):
    monkeypatch.delenv("TRUSTLLM_UPDATE_ORIGINS", raising=False)
    check = run_path(str(Path(__file__).resolve().parents[1] / "src/unlearnllm/release_metadata.py"))["update_origin_ok"]
    for ip in ("192.168.1.100", "10.0.0.1", "172.16.0.1", "172.31.255.254"):
        host = ip + ":8000"
        assert check("http://" + host, host)
        assert check("http://" + ip, ip + ":80")
        assert check("https://" + ip, ip + ":443", "https")
        assert not check("http://" + host, ip + ":9000")
        assert not check("https://" + host, host)
        assert not check("http://" + host, "192.168.2.2:8000")
    for host in ("172.32.0.1", "172.15.0.1", "169.254.1.1", "8.8.8.8", "example.org", "[bad"):
        assert not check("http://" + host, host)
    assert check("http://localhost:8000", "localhost:9000")
    assert check("http://127.0.0.1:9000", "127.0.0.1:8000")
    assert check("", "localhost")
    monkeypatch.setenv("TRUSTLLM_UPDATE_ORIGINS", "https://example.org")
    assert check("https://example.org", "localhost")
