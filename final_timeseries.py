import numpy as np
import pandas as pd
import json
import math
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
from pycaret.time_series import setup, compare_models, create_model, tune_model, finalize_model, predict_model, plot_model, save_model, load_model
from pycaret.time_series import pull
import sys
from statsmodels.tsa.vector_ar.var_model import VAR
import pickle
from tqdm import tqdm
import plotly.graph_objects as go
import logging
import matplotlib.pyplot as plt

import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CustomEncoder(json.JSONEncoder):
    def default(self, obj):
        if callable(obj):
            return {"Function": obj.__name__}
        if isinstance(obj, (np.int64, np.int32)):
            return int(obj)  # Convert np.int64 and np.int32 to Python int
        elif isinstance(obj, (np.float32, np.float64, np.float_)):
            return float(
                obj
            )  # Convert np.float32, np.float64, and np.float_ to Python float
        if isinstance(obj, list):
            return [self.default(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()  # Convert NumPy arrays to list
        elif isinstance(obj, pd.Series):
            return obj.to_dict()  # Convert Series to dictionary
        elif isinstance(obj, pd.DataFrame):
            return obj.to_dict(
                orient="records"
            )  # Convert DataFrame to list of dictionaries
        elif isinstance(obj, BaseEstimator):
            return {
                "modelName": obj.__class__.__name__,
                "modelParams": obj.get_params(),
            }
        elif hasattr(obj, "__class__") and obj.__class__.__name__ == "Memory":
            return {"Memory": "Non-serializable object"}
        elif isinstance(obj, np.dtype):
            return str(obj)
        return super().default(obj)


class TimeSeriesModelling:
    def __init__(self, data, config):
        # set all the variables here
        # print(config)
        self.data = data
        self.dateToPlot=None
        self.target = config.get("target", None)
        self.ignoreFeatures = config.get("ignoreFeatures", [])
        self.numericImputationTarget = config.get("numericImputationTarget", None)
        self.numericImputationExogenous = config.get("numericImputationExogenous", None)
        self.transformTarget = config.get("transformTarget", None)
        self.transformExogenous = config.get("transformExogenous", None)
        self.scaleTarget = config.get("scaleTarget", None)
        self.scaleExogenous = config.get("scaleExogenous", None)
        self.feTargetRr = config.get("feTargetRr", None)
        self.feExogenous = config.get("feExogenous", None)
        self.foldStrategy = config.get("foldStrategy", "expanding")
        self.fold = config.get("fold", 3)
        self.fh = config["fh"]
        self.hyperparameterSplit = config.get("hyperparameterSplit", "all")
        # self.ignoreSeasonality = config.get("ignore_seasonality", False)
        self.seasonalPeriod = config.get("seasonalPeriod", None)
        self.spDetection = config.get("spDetection", "auto")
        self.maxSpToConsider = config.get("maxSpToConsider", 60)
        self.removeHarmonics = config.get("removeHarmonics", False)
        self.harmonicOrderMethod = config.get("harmonicOrderMethod", None)
        self.coverage = config.get("coverage", 0.9)
        # self.enforceExogenus = config.get("enforce_exogenus", False)
        self.useGpu = config.get("useGpu", False)
        self.verbose = config.get("verbose", False)
        self.profile = config.get("profile", False)
        self.univariate = config.get("univariate", False)
        self.automaticBestModel = config.get("automaticBestModel", False)
        self.tuneModel = config.get("tuneModel", False)
        self.model = config.get("model", None)
        self.modelComparisionTable = None
        self.dateFeature = config.get("dateFeature", None)  # Updated here
        self.period = config.get("period", None) 
        self.seasonalPeriod = config.get("period", None)  # Updated here
        self.categoricalVariables = config.get("categoricalVariables", [])
        self.plottingPeriod = config.get("plottingPeriod", min(len(data), 100))
        self.predictions=None
        self.results = {}

    def fitForUnivariate(self):
        try:
            self.preprocessDataForUnivariate()
            setup(data=self.data, target=self.target, ignore_features=self.ignoreFeatures, numeric_imputation_target=self.numericImputationTarget, numeric_imputation_exogenous=self.numericImputationExogenous, transform_target=self.transformTarget, transform_exogenous=self.transformExogenous, scale_target=self.scaleTarget, scale_exogenous=self.scaleExogenous, fe_target_rr=self.feTargetRr, fe_exogenous=self.feExogenous, fold_strategy=self.foldStrategy, fold=self.fold, fh=self.fh, hyperparameter_split=self.hyperparameterSplit, seasonal_period=self.seasonalPeriod, sp_detection=self.spDetection, max_sp_to_consider=self.maxSpToConsider, remove_harmonics=self.removeHarmonics, harmonic_order_method=self.harmonicOrderMethod, coverage=self.coverage, use_gpu=self.useGpu, verbose=self.verbose, profile=self.profile, n_jobs=-1)
        except Exception as e:
            logger.error(f"Exception in setup of the model: {e}")

        try:
            if self.automaticBestModel:
                logger.info("Automatic best model selection")
                bestModel = compare_models(verbose=True)
                self.modelComparisionTable = pull()
            else:
                logger.info("Creating model as specified by the user")
                bestModel = create_model(self.model, verbose=True)

            if self.tuneModel:
                logger.info("Tuning the model")
                bestModel = tune_model(bestModel, verbose=True)

            finalModel = finalize_model(bestModel)
            logger.info("Model made")
            self.model = finalModel
            logger.info(self.model)
        except Exception as e:
            self.model = None
            logger.error(f"Exception in model creation and training initializing model to none: {e}")

        try:
            logger.info("Saving model")
            tqdm(save_model(self.model, "model"))
        except Exception as e:
            logger.error(f"Exception in saving model: {e}")

        actualModel = (
            self.model.steps[-1][1] if isinstance(self.model, Pipeline) else self.model
        )
        modelScores = pull()
        result = {
            'actualModelName': actualModel.__class__.__name__,
            'crossValidatedScores': modelScores.to_dict(orient='records'),
        }
        logger.info(result)
        self.predictions = self.predictUnivariate()
        return modelScores.to_dict(orient="records")

    def fitForMultivariate(self):
        self.prereprocessDataForMultivariate()
        model = VAR(endog=self.data)
        modelFit = model.fit()
        self.model = modelFit
        predictions = self.predictMultivariate()
        self.predictions = predictions
        logger.info(predictions)
        logger.info(modelFit.summary())
        logger.info("Saving Model")
        try:
            tqdm(pickle.dump(modelFit, open("model.pkl", "wb")))
        except Exception as e:
            logger.error(f"Exception in saving model: {e}")

    def predictUnivariate(self):
        pred = predict_model(self.model, fh=self.fh)
        return pred

    def predictMultivariate(self):
        pred = self.model.forecast(self.data[-self.fh:].values, self.fh)
        return pred

    def getForecast(self):
        predictions = None
        if len(self.data.columns) == 2:
            result1=self.fitForUnivariate()
            predictions = self.predictUnivariate()
            self.plotForUnivariate(result1)
            self.plotPredictionForUnivariate()
        else:
            self.fitForMultivariate()
            predictions = self.predictMultivariate()
            self.plotForMultivariate()
            self.correlationForMultivariate()
            self.plotPredictionForMutivariate()
        self.plot()
        print(self.results)
        logger.info(len(predictions))

    def plotForUnivariate(self, result):
        # Create line graph
        self.lineGraphUnivariate(result)
        # Create histogram
        self.histogramUnivariate(result)
        # Create bar graph
        self.barGraphUnivariate(result)

    def lineGraphUnivariate(self, avg_scores):
        # Extracting metrics and corresponding average values
        avg_scores_dict = self.calculate_average_scores(avg_scores)
        scores = list(avg_scores_dict.keys())
        avg_values = list(avg_scores_dict.values())

        # Creating a line graph
        fig = go.Figure(
            go.Scatter(
                x=scores,
                y=avg_values,
                mode="lines+markers",
                marker=dict(color="royalblue"),
            )
        )

        fig.update_layout(
            title="Average Scores from Cross-Validation (Line Graph)",
            xaxis_title="Metrics",
            yaxis_title="Average Value",
            template="plotly_white",
        )
        self.results["univariate_line_graph"] = fig.to_json()
        fig.show()

    def histogramUnivariate(self, avg_scores):
        # Extracting metrics and corresponding average values
        avg_scores_dict = self.calculate_average_scores(avg_scores)
        scores = list(avg_scores_dict.keys())
        avg_values = list(avg_scores_dict.values())

        # Creating a histogram
        fig = go.Figure(go.Histogram(x=avg_values, marker_color="royalblue"))

        fig.update_layout(
            title="Distribution of Average Scores from Cross-Validation (Histogram)",
            xaxis_title="Average Value",
            yaxis_title="Frequency",
            template="plotly_white",
        )
        self.results["univariate_histogram"] = fig.to_json()
        fig.show()

    def calculate_average_scores(self, model_scores_dict):
        # Extracting the individual scores
        mase_values = [score["MASE"] for score in model_scores_dict]
        rmsse_values = [score["RMSSE"] for score in model_scores_dict]
        mae_values = [score["MAE"] for score in model_scores_dict]
        rmse_values = [score["RMSE"] for score in model_scores_dict]
        mape_values = [score["MAPE"] for score in model_scores_dict]
        smape_values = [score["SMAPE"] for score in model_scores_dict]
        r2_values = [score["R2"] for score in model_scores_dict]

        # Calculating the average of each score
        avg_mase = np.mean(mase_values)
        avg_rmsse = np.mean(rmsse_values)
        avg_mae = np.mean(mae_values)
        avg_rmse = np.mean(rmse_values)
        avg_mape = np.mean(mape_values)
        avg_smape = np.mean(smape_values)
        avg_r2 = np.mean(r2_values)

        # Returning average scores
        return {
            "MASE": avg_mase,
            "RMSSE": avg_rmsse,
            "MAE": avg_mae,
            "RMSE": avg_rmse,
            "MAPE": avg_mape,
            "SMAPE": avg_smape
            # "R2": avg_r2,
        }

    def barGraphUnivariate(self, avg_scores):
        avg_scores_dict = self.calculate_average_scores(avg_scores)
        # Creating a bar graph
        scores = list(avg_scores_dict.keys())
        avg_values = list(avg_scores_dict.values())

        fig = go.Figure(go.Bar(x=scores, y=avg_values, marker_color="royalblue"))

        fig.update_layout(
            title="Average Scores from Cross-Validation(BarGraph)",
            xaxis_title="Metrics",
            yaxis_title="Average Value",
            template="plotly_white",
        )
        self.results["univariate_bar_graph"] = fig.to_json()
        fig.show()

    def plotForMultivariate(self):
        modelForPlotting=self.model
        scores={"aic":modelForPlotting.aic,"bic":modelForPlotting.bic,"hqic":modelForPlotting.hqic,"fpe":modelForPlotting.fpe}
        logger.info(scores)
        x=list(scores.keys())
        y=list(scores.values())
        fig=go.Figure()
        fig = go.Figure(go.Bar(x=x, y=y, marker_color="royalblue"))
        fig.update_layout(
            title="Metrics for the VAR model",
            xaxis_title="Metrics",
            yaxis_title="Score",
            template="plotly_white",
        )
        self.results["multivariate_metrics"] = fig.to_json()
        fig.show() #remove this

    def plot(self):
        figure=go.Figure()
        target=self.target
        figure.add_trace(go.Scatter(x=self.dateToPlot[-self.plottingPeriod:],y=self.data[target][-self.plottingPeriod:],mode='lines',name=target))
        self.results["pastData"] = figure.to_json()
        figure.show()

    def plotPredictionForUnivariate(self):
        figure = go.Figure()
        target = self.target
        period_idx = pd.PeriodIndex(self.predictions.index, dtype="period[D]")
        datetime_idx = period_idx.to_timestamp()
        figure.add_trace(
            go.Scatter(
                x=self.dateToPlot[-self.plottingPeriod :],
                y=self.data[target][-self.plottingPeriod :],
                mode="lines",
                name=target,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=datetime_idx,
                y=self.predictions["y_pred"],
                mode="lines",
                name="Predictions",
            )
        )
        self.results["UnivariatePlotWithPrediction"] = figure.to_json()
        figure.show()

    def plotPredictionForMutivariate(self):
        currentDate=self.data.index[-1]
        column_index=list(self.data.columns).index(self.target)
        pred=[float(i[column_index]) for i in self.predictions]
        dates=pd.date_range(currentDate.to_timestamp(),freq=self.period,periods=self.fh)
        figure = go.Figure()
        target = self.target
        period_idx = pd.PeriodIndex(dates)
        datetime_idx = period_idx.to_timestamp()
        figure.add_trace(
            go.Scatter(
                x=self.dateToPlot[-self.plottingPeriod :],
                y=self.data[target][-self.plottingPeriod :],
                mode="lines",
                name=target,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=dates,
                y=pred,
                mode="lines",
                name="Predictions",
            )
        )
        self.results["MultivariatePlotWithPrediction"] = figure.to_json()
        figure.show()

    def preprocessDataForUnivariate(self):
        try:
            logger.info("Preprocessing data for univariate")
            dataCopy = self.data.copy()
            self.dateToPlot=dataCopy[self.dateFeature]
            dataCopy = dataCopy.set_index(self.dateFeature)
            dataCopy.index = pd.to_datetime(dataCopy.index).to_period(self.seasonalPeriod)
        except:
            dateFormatDetected = {}
            for value in self.data[self.dateFeature]:
                format_detected = self.isDate(value)
                if format_detected:
                    dateFormatDetected = format_detected
                    break  # Stop after the first detected format
            try:
                if dateFormatDetected:
                    dataCopy.index = pd.to_datetime(dataCopy.index, format=dateFormatDetected).to_period(self.period)
                else:
                    logger.warning("No valid date format detected. Using default conversion.")
                    dataCopy.index = pd.to_datetime(dataCopy.index).to_period(self.period)
            except ValueError as e:
                logger.error(f"Error converting index to datetime: {e}")
        finally:
            dataCopy[self.target] = pd.to_numeric(dataCopy[self.target], errors='coerce')
            dataCopy[self.target] = dataCopy[self.target].fillna(method="ffill")
            idx = pd.period_range(min(dataCopy.index), max(dataCopy.index))
            dataCopy = dataCopy.reindex(idx, fill_value=np.nan)
            if dataCopy.isnull().sum().sum() > 0 and self.numericImputationTarget is None:
                logger.info("Data has missing values")
                self.numericImputationTarget = "mean"
            logger.info("Data preprocessed")
            self.data = dataCopy

    def prereprocessDataForMultivariate(self):
        logger.info("Preprocessing data for multivariate data")
        dataCopy = self.data.copy()
        self.dateToPlot = dataCopy[self.dateFeature]
        dataCopy = dataCopy.set_index(self.dateFeature)
        dataCopy.index = pd.to_datetime(dataCopy.index).to_period(self.period)
        dataCopy.drop(self.categoricalVariables, axis=1, inplace=True)
        self.data = dataCopy

    def correlationForMultivariate(self):
        data=self.data
        correlationsSpearman=data.drop(self.target,axis=1).corrwith(data[self.target],method="spearman")
        correlationsKendall=data.drop(self.target,axis=1).corrwith(data[self.target],method="kendall")
        self.results["correlation_spearman"]=self.plotCorrelation(correlationsSpearman,"Spearman")
        self.results["correlation_kendall"]=self.plotCorrelation(correlationsKendall,"Kendall")

    def plotCorrelation(self,correlations,correlationType):
        logger.info(correlations)
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=correlations.index, y=correlations.values, marker_color="royalblue"
            )
        )
        title = f"{correlationType} Correlation of target with other features"
        fig.update_layout(
            title=title,
            xaxis_title="Features",
            yaxis_title="Correlation",
            template="plotly_white",
        )
        fig.show()
        return fig.to_json()

    def dateFormats(self):
        return [
            '%Y', '%Y-%m-%d', '%d-%m-%Y', '%m/%d/%Y', '%Y/%m/%d', '%d/%m/%Y',
            '%b %d, %Y', '%d %b, %Y', '%B %d, %Y', '%d %B, %Y', '%Y-%m-%d %H:%M:%S',
            '%d-%m-%Y %H:%M:%S', '%m/%d/%Y %H:%M:%S', '%d/%m/%Y %H:%M:%S',
            '%Y%m%d', '%d%m%Y', '%m%d%Y',
            '%Y-%m', '%m-%Y', '%Y/%m', '%m/%Y', '%b %Y', '%B %Y', '%H:%M', '%H:%M:%S',
            '%Y-%m-%dT%H:%M:%S', '%Y-%m-%dT%H:%M:%SZ', '%Y-%m-%d %H:%M', '%d-%m-%Y %H:%M',
            '%m/%d/%Y %H:%M', '%d/%m/%Y %H:%M', '%Y-%b-%d', '%Y-%B-%d',
            '%d-%b-%Y', '%d-%B-%Y', '%Y-%b-%d %H:%M:%S', '%Y-%B-%d %H:%M:%S',
            '%d-%b-%Y %H:%M:%S', '%d-%B-%Y %H:%M:%S'
        ]    
    def isDate(self, string):
            dateFormats = self.dateFormats()
            for fmt in dateFormats:
                try:
                    datetime.strptime(string, fmt)
                    return fmt
                except ValueError:
                    continue
            return False

class TimeSeriesModelPredictor(TimeSeriesModelling):
    def __init__(self, data, config):
        self.modelFilepath = config.get("model_filepath")
        if not self.modelFilepath:
            raise ValueError(
                "Model filepath must be provided in the config dictionary."
            )
        self.data = data
        self.dateFeature = config.get("date_feature", None)
        self.target = config.get("target", None)
        self.period = config.get("period", None)
        self.fh = config.get("fh", 10)

    def predictUnivariate(self):
        model = load_model(self.modelFilepath)
        predictions = predict_model(model, fh=self.fh)
        return predictions

    def predictMultivariate(self):
        self.prereprocessDataForMultivariate()
        model = pickle.load(open(self.modelFilepath, "rb"))
        modelFit = model
        predictions = modelFit.forecast(self.data[-self.fh:].values, self.fh)
        return predictions

PATH = "daily-minimum-temperatures-in-me.csv"
df = pd.read_csv(PATH, parse_dates=True)

config = {
    # "data": df,
    "target": "Daily minimum temperatures",
    "ignoreFeatures": [],
    "numericImputation_target": None,
    "numericImputationExogenous": None,
    "transformTarget": None,
    "transformExogenous": None,
    "scaleTarget": None,
    "scaleExogenous": None,
    "feTargetRr": None,
    "feExogenous": None,
    "foldStrategy": "expanding",
    "fold": 3,
    "fh": 10,
    "hyperparameterSplit": "all",
    "spDetection": "auto",
    "maxSpToConsider": 60,
    "removeHarmonics": False,
    "harmonicOrderMethod": "harmonic_strength",
    "coverage": 0.9,
    "usGpu": False,
    "verbose": False,
    "profile": False,
    "univariate": False,
    "automaticBestModel": False,
    "tuneModel": False,
    "model": "arima",
    "dateFeature": "Date",
    "period": "D",
    "categoricalVariables": [],
    "modelFilepath": "model.pkl",
    "plottingPeriod": min(100, len(df)),
}

model = TimeSeriesModelling(df, config).getForecast()
