# pylint: disable=missing-module-docstring
import pathlib

import yaml

from .conftest import TEST_SUITES, findfiles, get_selected_test_paths


def test_all_cases_in_testsuites():
    """raise error, e.g., if a newly added example is not within TEST_SUITES dict"""
    tmp = findfiles(
        pathlib.Path(__file__)
        .parent.parent.parent.absolute()
        .joinpath("examples")
        .joinpath("PySDM_examples"),
        r".*\.(py|ipynb)$",
    )
    all_files = list(
        filter(
            lambda x: pathlib.Path(x).name != "__init__.py",
            tmp,
        )
    )

    selected_paths_set = set()
    for suite_name in TEST_SUITES:
        selected_paths_set.update(
            map(str, get_selected_test_paths(suite_name, all_files))
        )

    assert len(all_files) > 0
    assert selected_paths_set == set(all_files)


def test_no_cases_in_multiple_testsuites():
    """raise an error if an example is featured in multiple TEST_SUITES"""
    flattened_suites = sum(list(TEST_SUITES.values()), [])

    assert len(set(flattened_suites)) == len(flattened_suites)


def test_all_test_suites_are_on_ci():
    workflow_file_path = (
        pathlib.Path(__file__)
        .parent.parent.parent.absolute()
        .joinpath(".github")
        .joinpath("workflows")
        .joinpath("tests.yml")
    )
    with open(workflow_file_path, "r", encoding="utf8") as workflow_file:
        d = yaml.safe_load(workflow_file)
        ci_test_suites_lst = d["jobs"]["examples"]["strategy"]["matrix"]["test-suite"]
        ci_test_suites_set = set(ci_test_suites_lst)

        assert len(ci_test_suites_set) > 0
        assert len(ci_test_suites_lst) == len(ci_test_suites_set)
        assert ci_test_suites_set == set(TEST_SUITES.keys())


def test_all_example_inits_include_badges():
    """raise an error if an example __init__.py omits a notebook's badges include"""
    examples_root = (
        pathlib.Path(__file__)
        .parent.parent.parent.absolute()
        .joinpath("examples")
        .joinpath("PySDM_examples")
    )
    notebooks = findfiles(examples_root, r".*\.ipynb$")
    assert len(notebooks) > 0

    missing = []
    for notebook_path in sorted(notebooks):
        nb_path = pathlib.Path(notebook_path)
        init_path = nb_path.parent / "__init__.py"
        expected_include = f".. include:: ./{nb_path.name}.badges.md"
        if not init_path.is_file():
            missing.append(f"{init_path} (missing file for {nb_path.name})")
            continue
        lines = init_path.read_text(encoding="utf-8").splitlines()
        if not any(line.strip() == expected_include for line in lines):
            missing.append(f"{init_path}: missing '{expected_include}'")

    assert not missing, "\n".join(missing)
