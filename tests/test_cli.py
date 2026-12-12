from ragbench.cli.main import build_parser


def test_cli_routes_each_command_to_its_focused_module():
    parser = build_parser()
    cases = {
        "datasets": (["datasets"], "ragbench.cli.evaluate"),
        "audit": (["audit", "--dataset", "techqa"], "ragbench.cli.evaluate"),
        "study": (["study"], "ragbench.cli.analyze"),
        "chunking-study": (["chunking-study"], "ragbench.cli.analyze"),
        "run": (["run", "--experiment", "baseline"], "ragbench.cli.run"),
        "list-runs": (["list-runs"], "ragbench.cli.report"),
        "compare": (["compare", "--runs", "one", "two"], "ragbench.cli.report"),
        "report": (["report", "--run", "one"], "ragbench.cli.report"),
        "final-report": (
            ["final-report", "--dataset", "techqa"],
            "ragbench.cli.report",
        ),
    }

    for command, (argv, module) in cases.items():
        args = parser.parse_args(argv)
        assert args.command == command
        assert args.func.__module__ == module
