predict:

python3 task03_weather/model3.py --predict --input_x path/to/test.X --model task03_weather/model3.joblib --preds task03.CT

retrain:

python3 task03_weather/model3.py --train --data_dir path/to/task03_noaa_rain_tomorrow --model task03_weather/model3.joblib