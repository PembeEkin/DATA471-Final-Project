import argparse

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def preprocessFeatures(X):
    #pressure change 
    pressure_change = X[:, 30] - X[:, 38]

    #wind and time of year wrap around so use angles to measure them insead so 
    #jan 1 and dec31 are not far away

    # wind directions (degrees) to sin and cos
    wind_cols = [4, 6, 12, 14, 20, 22, 28, 36, 44]
    wind_rad = np.radians(X[:, wind_cols])
    wind_sin = np.sin(wind_rad)
    wind_cos = np.cos(wind_rad)

    #day_of_year to sin and cos
    day_angle = 2 * np.pi * X[:, 48] / 365.25
    day_sin = np.sin(day_angle)
    day_cos = np.cos(day_angle)

    #drop the original wind direction and day_of_year columns
    X_kept = np.delete(X, wind_cols + [48], axis=1)

    return np.column_stack([X_kept, pressure_change, wind_sin, wind_cos, day_sin, day_cos])


def evaluate(model):
    #bring in the dev data
    devx = np.loadtxt("task03_noaa_rain_tomorrow/dev.X")
    devy = np.loadtxt("task03_noaa_rain_tomorrow/dev.CT")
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
    args = parser.parse_args()

    if args.train:
        #bring in the data
        trainx = np.loadtxt("task03_noaa_rain_tomorrow/train.X")
        trainy = np.loadtxt("task03_noaa_rain_tomorrow/train.CT")
        trainx = preprocessFeatures(trainx)
        #training the model
        model = HistGradientBoostingClassifier(class_weight="balanced",
                                               learning_rate=0.05, max_leaf_nodes=7,
                                               max_iter=100, min_samples_leaf=40,
                                               l2_regularization=1.0, random_state=args.seed)
        model.fit(trainx, trainy)
        joblib.dump(model, args.model)
        print("saved model to", args.model)
        evaluate(model)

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
        evaluate(model)


if __name__ == "__main__":
    main()