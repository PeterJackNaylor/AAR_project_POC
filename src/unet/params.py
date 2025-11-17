import argparse

def parser_f():
    parser = argparse.ArgumentParser(
        description="Predicting AAR",
    )
    parser.add_argument("--data", type=str, help="Data path folder")
    parser.add_argument(
        "--name", default="name", type=str, help="name to use"
    )
    parser.add_argument(
        "--trial", default=50, type=int, help="number of trials"
    )
    args = parser.parse_args()
    print("WITH GIULIA DEFINE DATALOAD FOR VAL TEST")
    args.data_validation = args.data
    return args

param = {
    "BS": 2,
    "N_EPOCHS": 2,
    "SAVE_EVERY": 1,
    "TRIALS": 5,
}
