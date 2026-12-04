USAGE = """python -m sip <command> [arguments]

    loop       SIP's rounds: collect, pack, train (sip.method.loop)
    evaluate   a checkpoint on the fixed evaluation sets (sip.evaluation.evaluate)
    report     success rates and paired comparisons (sip.evaluation.report)
    prepare    one-time preparation of task lists, text contexts and evaluation scenes (sip.envs.prepare)
"""
import importlib
import sys

COMMANDS = {"loop": "sip.method.loop", "evaluate": "sip.evaluation.evaluate", "report": "sip.evaluation.report",
            "prepare": "sip.envs.prepare"}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(USAGE)
    command = sys.argv.pop(1)
    sys.argv[0] = f"python -m sip {command}"
    importlib.import_module(COMMANDS[command]).main()


if __name__ == "__main__":
    main()
