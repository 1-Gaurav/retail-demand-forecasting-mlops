"""Basic tests for the project setup application."""

from src.main import CURRENT_PHASE, PROJECT_NAME, main


def test_project_name_is_correct():
    assert PROJECT_NAME == "Azure MLOps Pipeline"


def test_phase_number_is_correct():
    assert CURRENT_PHASE == 1


def test_main_prints_expected_output(capsys):
    main()

    output = capsys.readouterr().out
    assert output == (
        "Project: Azure MLOps Pipeline\n"
        "Phase: 1\n"
        "Status: Python setup successful\n"
    )
