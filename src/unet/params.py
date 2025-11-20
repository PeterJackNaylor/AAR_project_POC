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
        "--transform", default="pca", type=str, help="transform"
    )

    parser.add_argument(
        "--trial", default=50, type=int, help="number of trials"
    )
    args = parser.parse_args()
    
    return args

param = {
    "BS": 8,
    "N_EPOCHS": 40,
    "SAVE_EVERY": 5,
    "TRIALS": 40,
}
# param = {
#     "BS": 8,
#     "N_EPOCHS": 1,
#     "SAVE_EVERY": 1,
#     "TRIALS": 5,
# }
