DEFAULT_RECBOLE_CONFIG_DICT = {
    "show_progress": False,
    "eval_step": 999,
    "epochs": 1,
    "load_col": {
        "inter": "*",
        "user": "*",
        "item": "*",
    },
    "device": "cpu",
    "use_gpu": False,
    "dataset": "ml-100k",
    "seed": 2020,
    "eval_args": {
        "split": {"RS": [0.9, 0.0, 0.1]},
        "order": "TO",
        "group_by": "user",
        "mode": {"valid": "full", "test": "full"},
    },
}
