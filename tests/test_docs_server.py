from unlearning_toolkit.docs_server import build_catalog, source_files


def test_unlearning_docs_catalog_is_standalone():
    catalog = build_catalog()

    assert set(catalog) == {"unlearning"}
    info = catalog["unlearning"]
    assert "README.md" in info["sources"]
    assert "configs/benchmarks.yaml" in info["configs"]
    assert "loss" in info["extensions"]
    assert "method" in info["extensions"]


def test_docs_source_allowlist_stays_inside_project():
    root = next(iter(source_files().values())).parents[1]
    assert all(path.is_relative_to(root) for path in source_files().values())
