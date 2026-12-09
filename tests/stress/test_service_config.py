"""Tests of the service config rendering and binary selection."""

import tomllib
from pathlib import Path

import pytest

import service
from common import EnvironmentFailure, parse_duration
from service import load_template, render_config, retention_of, shared_memory_state


@pytest.fixture(scope="module")
def template():
    return load_template()


def test_template_differs_from_functional_config(template):
    assert {logger["level"] for logger in template["logging"].values()} == {"info"}
    assert retention_of(template) == {
        "log_faces_ttl": "10m", "log_faces_cleanup_interval": "1m",
        "events_ttl": "10m", "events_cleanup_interval": "1m",
        "log_barcodes_ttl": "10m", "log_barcodes_cleanup_interval": "1m",
        "events_log_ttl": "10m", "events_log_cleanup_interval": "1m",
        "failed_ttl": "10m",
    }
    frs, lprs = template["frs"], template["lprs"]
    assert "pipelines-per-cpu" not in frs and "pipelines-per-cpu" not in lprs


def test_screenshot_dirs_match_template(template):
    frs, lprs = template["frs"], template["lprs"]
    for key in ("screenshots-path", "events-path", "barcodes-path"):
        assert Path(frs[key]).is_relative_to(service.SCREENSHOT_DIRS["frs"])
    for key in ("screenshots-path", "failed-path"):
        assert Path(lprs[key]).is_relative_to(service.SCREENSHOT_DIRS["lprs"])


def test_render_keeps_template_by_default(template):
    config = render_config(template)
    assert retention_of(config) == retention_of(template)
    assert "pipelines-per-cpu" not in config["frs"]
    # The template itself is not changed
    assert config is not template


def test_retention_overrides(template):
    config = render_config(template,
                           retention={"log_faces_ttl": "5m", "events_log_cleanup_interval": "30s",
                                      "failed_ttl": None})
    effective = retention_of(config)
    assert effective["log_faces_ttl"] == "5m"
    assert effective["events_log_cleanup_interval"] == "30s"
    assert effective["failed_ttl"] == "10m"
    assert retention_of(template)["log_faces_ttl"] == "10m"
    assert config["lprs"]["events-log-cleanup-interval"] == "30s"


def test_invalid_retention(template):
    with pytest.raises(EnvironmentFailure):
        render_config(template, retention={"events_ttl": "1.5m"})


def test_pipelines_per_cpu_in_both_subsystems():
    config = render_config(load_template(), pipelines_per_cpu=16)
    assert config["frs"]["pipelines-per-cpu"] == 16
    assert config["lprs"]["pipelines-per-cpu"] == 16


def test_pipelines_per_cpu_positive():
    with pytest.raises(EnvironmentFailure):
        render_config(load_template(), pipelines_per_cpu=0)


def test_pg_port_and_log_dir(template):
    config = render_config(template, port=5433, log_dir="/tmp/test_falprs/logs/frs-ppc8")
    assert config["frs"]["database"]["dsn"].endswith("@localhost:5433/test_frs")
    assert config["lprs"]["database"]["dsn"].endswith("@localhost:5433/test_lprs")
    files = service.log_files(config)
    assert files["frs"] == Path("/tmp/test_falprs/logs/frs-ppc8/frs-log.txt")
    assert files["default"] == Path("/tmp/test_falprs/logs/frs-ppc8/log.txt")


def test_written_config_reloads(tmp_path):
    config = render_config(load_template(), pipelines_per_cpu=8)
    path = service.write_config(config, tmp_path / "c.toml")
    assert tomllib.loads(path.read_text()) == config


def test_binary_path():
    assert service.binary_path({}) == service.REPO_DIR / "target/release/falprs"
    assert service.binary_path({"FALPRS_BIN": "/opt/x/falprs"}) == Path("/opt/x/falprs")
    with pytest.raises(EnvironmentFailure):
        service.check_binary(Path("/nonexistent/falprs"))
    assert service.pg_port({}) == 5432 and service.pg_port({"pg_port": "6432"}) == 6432


def test_service_cpus():
    assert 1 <= service.service_cpus() <= len(__import__("os").sched_getaffinity(0))


def test_parse_duration():
    assert parse_duration("250ms") == 0.25
    assert parse_duration("0") == 0
    assert parse_duration("2m") == 120
    assert parse_duration("4h") == 4 * 3600
    assert parse_duration("1.5s") == 1.5
    assert parse_duration("5w") is None


def test_async_commit_sql():
    assert service.async_commit_sql() == ("alter database test_frs set synchronous_commit = off;\n"
                                          "alter database test_lprs set synchronous_commit = off;\n")


def test_allocator_env():
    environ = {"MALLOC_ARENA_MAX": "2", "GLIBC_TUNABLES": "glibc.malloc.trim_threshold=0", "PATH": "/usr/bin",
               "LD_PRELOAD": "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2", "MIMALLOC_PURGE_DELAY": "0",
               "MALLOC_CONF": "background_thread:true", "LD_LIBRARY_PATH": "/opt/lib", "MIMALLOCX": "1",
               "_RJEM_MALLOC_CONF": "thp:never"}
    assert service.allocator_env(environ) == {
        "GLIBC_TUNABLES": "glibc.malloc.trim_threshold=0", "LD_PRELOAD": "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2",
        "MALLOC_ARENA_MAX": "2", "MALLOC_CONF": "background_thread:true", "MIMALLOC_PURGE_DELAY": "0",
        "_RJEM_MALLOC_CONF": "thp:never"}
    assert service.allocator_env({"PATH": "/usr/bin"}) == {}


def test_shared_memory_switched_off():
    assert "inference" not in render_config(load_template())
    config = render_config(load_template(), shared_memory=False)
    assert config["inference"]["shared-memory"] is False


def test_shared_memory_state_from_the_logs(tmp_path):
    assert shared_memory_state([tmp_path]).startswith("not used")
    (tmp_path / "log.txt").write_text(
        "tskv\ttimestamp=2026-11-18T10:53:47\tlevel=INFO\tmodule=run ( main.rs:142 )\t"
        "text=shared memory enabled for 127.0.0.1:8001\n")
    assert shared_memory_state([tmp_path]) == "on for 127.0.0.1:8001"
    with (tmp_path / "log.txt").open("a") as log:
        log.write("tskv\tlevel=WARNING\ttext=no shared memory for 10.0.0.2:8001, its inputs go over gRPC\n")
    assert shared_memory_state([tmp_path]).startswith("unavailable, inputs over gRPC: no shared memory for 10.0.0.2:8001")
