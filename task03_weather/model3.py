import argparse
import os

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

def preprocessFeatures(X): 
    pressure_change = X[:, 30] - X[:, 38]
    #wind and time of year wrap around, so fold them in half
    #values go up to a peak then come back down, so close values stay close
    #wind directions: fold at 180 degrees (0 = north, 180 = south)
    wind_cols = [4, 6, 12, 14, 20, 22, 28, 36, 44]
    wind = X[:, wind_cols]
    wind = np.where(wind > 180, 360 - wind, wind)
    #day_of_year: fold at mid year (peak at day 183)
    day = X[:, 48]
    day = np.where(day > 183, 366 - day, day)

    #drop the original wind direction and day_of_year columns
    X_kept = np.delete(X, wind_cols + [48], axis=1)

    return np.column_stack([X_kept, pressure_change, wind, day])

def evaluate(model, dataDir):
    #bring in the dev data
    devx = np.loadtxt(os.path.join(dataDir, "dev.X"))
    devy = np.loadtxt(os.path.join(dataDir, "dev.CT"))
    devx = preprocessFeatures(devx)
    #test the data
    pred = model.predict(devx)
    #print results
    print("accuracy:", accuracy_score(devy, pred))
    print("F1:", f1_score(devy, pred))
    print(confusion_matrix(devy, pred))


def main():
    parser = argparse.ArgumentParser(prog="model3.py",
                                     description="Task 3: predict rain tomorrow at Bellingham (1 = rain, 0 = no rain).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true",
                      help="train on train.X and train.CT, save the model, then score it on dev")
    mode.add_argument("--predict", action="store_true",
                      help="load the saved model and write predictions for --input_x to --preds")
    mode.add_argument("--eval", action="store_true",
                      help="load the saved model and score it on dev.X and dev.CT")
    parser.add_argument("--model", default="model3.joblib",
                        help="saved model file")
    parser.add_argument("--input_x",
                        help="input .X file to predict (required with --predict)")
    parser.add_argument("--preds", default="task03.CT",
                        help="output .CT file, one 0 or 1 per line")
    parser.add_argument("--seed", type=int, default=0,
                        help="random seed for reproducibility")
    parser.add_argument("--data_dir", default=".",
                        help="folder with train.X/.CT and dev.X/.CT")
    args = parser.parse_args()

    if args.train:
        trainx = np.loadtxt(os.path.join(args.data_dir, "train.X"))
        trainy = np.loadtxt(os.path.join(args.data_dir, "train.CT"))
        trainx = preprocessFeatures(trainx)
        
        model = HistGradientBoostingClassifier(class_weight="balanced",
                                               learning_rate=0.05, max_leaf_nodes=7,
                                               max_iter=100, min_samples_leaf=80,
                                               l2_regularization=1.0, random_state=args.seed)
        model.fit(trainx, trainy)
        joblib.dump(model, args.model)
        print("saved model to", args.model)
        evaluate(model, args.data_dir)

    elif args.predict:
        if args.input_x is None:
            parser.error("--predict requires --input_x")
        model = joblib.load(args.model)
        x = np.loadtxt(args.input_x)
        x = preprocessFeatures(x)
        pred = model.predict(x)
        np.savetxt(args.preds, pred, fmt="%d")
        print("wrote", len(pred), "predictions to", args.preds)

    elif args.eval:
        model = joblib.load(args.model)
        evaluate(model, args.data_dir)


if __name__ == "__main__":
    main()