import argparse
import os

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error

GFA_COL = 6  #PropertyGFATotal, the buildings floor area in sq ft

def loadCategories(path):
    #keep only the values, with spaces removed and uppercased so spellings match
    rows = []
    for line in open(path):
        pairs = line.strip().split(" | ")
        rows.append([pair.split("=", 1)[1].replace(" ", "").upper() for pair in pairs])
    return rows

def buildVocab(rows):
    #one dictionary per column that turns each category into a number
    vocab = []
    for column in zip(*rows):
        values = sorted(set(column))
        vocab.append({value: code for code, value in enumerate(values)})
    return vocab

def preprocessFeatures(X, txtPath, vocab):
    #categories not seen in train become nan (missing)
    codes = []
    for row in loadCategories(txtPath):
        codes.append([colVocab.get(value, np.nan) for colVocab, value in zip(vocab, row)])

    #categories first so they are always the first columns
    return np.column_stack([np.array(codes, dtype=float), X])

def predictEmissions(model, vocab, xPath):
    #the .txt file with the categories sits next to the .X file
    X = np.loadtxt(xPath)
    txtPath = os.path.splitext(xPath)[0] + ".txt"
    features = preprocessFeatures(X, txtPath, vocab)
    #the model predicts log(emissions per sq ft), so convert back to tons
    return np.exp(model.predict(features)) * X[:, GFA_COL]

def evaluate(model, vocab, dataDir):
    devy = np.loadtxt(os.path.join(dataDir, "dev.RT"))
    pred = predictEmissions(model, vocab, os.path.join(dataDir, "dev.X"))
    print("log MSE:", mean_squared_error(np.log1p(devy), np.log1p(pred)))


def main():
    parser = argparse.ArgumentParser(prog="model11.py",
                                     description="Task 11: predict total GHG emissions (metric tons CO2e) for Seattle buildings.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true",
                      help="train on train.X and train.RT, save the model, then score it on dev")
    mode.add_argument("--predict", action="store_true",
                      help="load the saved model and write predictions for --input_x to --preds")
    mode.add_argument("--eval", action="store_true",
                      help="load the saved model and score it on dev.X and dev.RT")
    parser.add_argument("--data_dir", default=".",
                        help="folder with train.X/.txt/.RT and dev.X/.txt/.RT")
    parser.add_argument("--model", default="model11.joblib",
                        help="saved model file")
    parser.add_argument("--input_x",
                        help="input .X file to predict, with a matching .txt next to it (required with --predict)")
    parser.add_argument("--preds", default="task11.RT",
                        help="output .RT file, one emissions value per line")
    parser.add_argument("--seed", type=int, default=0,
                        help="random seed for reproducibility")
    args = parser.parse_args()

    if args.train:
        trainx = np.loadtxt(os.path.join(args.data_dir, "train.X"))
        trainy = np.loadtxt(os.path.join(args.data_dir, "train.RT"))
        trainTxt = os.path.join(args.data_dir, "train.txt")
        vocab = buildVocab(loadCategories(trainTxt))
        features = preprocessFeatures(trainx, trainTxt, vocab)
        model = HistGradientBoostingRegressor(categorical_features=list(range(len(vocab))),
                                              learning_rate=0.05,
                                              max_iter=200,
                                              max_leaf_nodes=15,
                                              min_samples_leaf=50,
                                              l2_regularization=1.0,
                                              early_stopping=False,
                                              random_state=args.seed)
        #train on log(emissions per sq ft) so the trees only learn intensity
        model.fit(features, np.log(trainy / trainx[:, GFA_COL]))
        #save the vocab with the model so predict/eval use the same codes
        joblib.dump((model, vocab), args.model)
        print("saved model to", args.model)
        evaluate(model, vocab, args.data_dir)

    elif args.predict:
        if args.input_x is None:
            parser.error("--predict requires --input_x")
        model, vocab = joblib.load(args.model)
        pred = predictEmissions(model, vocab, args.input_x)
        np.savetxt(args.preds, pred, fmt="%.4f")
        print("wrote", len(pred), "predictions to", args.preds)

    elif args.eval:
        model, vocab = joblib.load(args.model)
        evaluate(model, vocab, args.data_dir)


if __name__ == "__main__":
    main()