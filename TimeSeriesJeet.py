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
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle
from tqdm import tqdm
import plotly.graph_objects as go

class TimeSeriesModelling:
    def __init__(self, data, config):
        # set all the variables here
        # print(config)
        self.data = data
        self.target = config.get("target", None)
        self.ignoreFeatures = config.get("ignore_features", [])
        self.numericImputationTarget = config.get("numeric_imputation_target", None)
        self.numericImputationExogenous = config.get("numeric_imputation_exogenous", None)
        self.transformTarget = config.get("transform_target", None)
        self.transformExogenous = config.get("transform_exogenous", None)
        self.scaleTarget = config.get("scale_target", None)
        self.scaleExogenous = config.get("scale_exogenous", None)
        self.feTargetRr = config.get("fe_target_rr", None)
        self.feExogenous = config.get("fe_exogenous", None)
        self.foldStrategy = config.get("fold_strategy", "expanding")
        self.fold = config.get("fold", 3)
        self.fh = config["fh"]
        self.hyperparameterSplit = config.get("hyperparameter_split", "all")
        # self.ignoreSeasonality = config.get("ignore_seasonality", False)
        self.seasonalPeriod = config.get("seasonal_period", None)
        self.spDetection = config.get("sp_detection", "auto")
        self.maxSpToConsider = config.get("max_sp_to_consider", 60)
        self.removeHarmonics = config.get("remove_harmonics", False)
        self.harmonicOrderMethod = config.get("harmonic_order_method", None)
        self.coverage = config.get("coverage", 0.9)
        # self.enforceExogenus = config.get("enforce_exogenus", False)
        self.useGpu = config.get("use_gpu", False)
        self.verbose = config.get("verbose", False)
        self.profile = config.get("profile", False)
        self.univariate = config.get("univariate", False)
        self.automaticBestModel = config.get("automatic_best_model", False)
        self.tuneModel = config.get("tune_model", False)
        self.model = config.get("model", None)
        self.modelComparisionTable = None
        self.dateFeature = config.get("date_feature", None)  # Updated here
        self.period = config.get("period", None) 
        self.seasonalPeriod = config.get("period", None)  # Updated here
        self.categoricalVariables = config.get("categorical_variables", [])
        self.plottingPeriod = config.get("plotting_period", min(len(data), 100))
        self.results = {}

    def fitForUnivariate(self):
        try:
            self.preprocessDataForUnivariate()
            setup(data=self.data, target=self.target, ignore_features=self.ignoreFeatures, numeric_imputation_target=self.numericImputationTarget, numeric_imputation_exogenous=self.numericImputationExogenous, transform_target=self.transformTarget, transform_exogenous=self.transformExogenous, scale_target=self.scaleTarget, scale_exogenous=self.scaleExogenous, fe_target_rr=self.feTargetRr, fe_exogenous=self.feExogenous, fold_strategy=self.foldStrategy, fold=self.fold, fh=self.fh, hyperparameter_split=self.hyperparameterSplit, seasonal_period=self.seasonalPeriod, sp_detection=self.spDetection, max_sp_to_consider=self.maxSpToConsider, remove_harmonics=self.removeHarmonics, harmonic_order_method=self.harmonicOrderMethod, coverage=self.coverage, use_gpu=self.useGpu, verbose=self.verbose, profile=self.profile, n_jobs=-1)
        except Exception as e:
            return print(f"Exception in setup of the model: {e}")

        try:
            if self.automaticBestModel:
                print("Automatic best model selection")
                bestModel = compare_models(verbose=True)
                self.modelComparisionTable = pull()
            else:
                print("Creating model as specified by the user")
                bestModel = create_model(self.model, verbose=True)
            
            if self.tuneModel:
                print("Tuning the model")
                bestModel = tune_model(bestModel, verbose=True)
            
            finalModel = finalize_model(bestModel)
            print("Model made")
            self.model = finalModel
            print(self.model)
        except Exception as e:
            self.model = None
            print(f"Exception in model creation and training initializing model to none: {e}")
        
        try:
            print("Saving model")
            tqdm(save_model(self.model, "model"))
        except Exception as e:
            print(f"Exception in saving model: {e}")

        actualModel = (
            self.model.steps[-1][1] if isinstance(self.model, Pipeline) else self.model
        )
        modelScores = pull()
        result = {
            'actualModelName': actualModel.__class__.__name__,
            'crossValidatedScores': modelScores.to_json(orient='records')
        }
        print(result)

    def fitForMultivariate(self):
        self.prereprocessDataForMultivariate()
        model = VAR(endog=self.data)
        modelFit = model.fit()
        predictions = modelFit.forecast(self.data[-self.fh:].values, self.fh)
        print(predictions)
        self.model = modelFit
        print("Saving Model")
        try:
            tqdm(pickle.dump(modelFit, open("timeseries.pkl", "wb")))
        except Exception as e:
            print(f"Exception in saving model: {e}")

    def predictUnivariate(self):
        pred = predict_model(self.model, fh=self.fh)
        return pred

    def predictMultivariate(self):
        pred = self.model.forecast(self.data[-self.fh:].values, self.fh)
        return pred

    def getForecast(self):
        predictions = None
        if len(self.data.columns) == 2:
            self.fitForUnivariate()
            predictions = self.predictUnivariate()
            self.plotForUnivariate()
        else:
            self.fitForMultivariate()
            predictions = self.predictMultivariate()
        print(len(predictions))

    def plotForUnivariate(self):
         # Create line graph
        self.lineGraphUnivariate()
         # Create histogram
        self.histogramUnivariate()
        # Create bar graph
        self.barGraphUnivariate()

    def lineGraphUnivariate(self):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=self.data.index, y=self.data[self.target], mode='lines+markers'))
        fig.update_layout(
            title='Time Series Plot - Univariate Analysis',
            xaxis_title='Date',
            yaxis_title=self.target,
            showlegend=False,
            template='plotly_white'
        )
        fig.show()

    def histogramUnivariate(self):
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=self.data[self.target]))
        fig.update_layout(
            title='Histogram - Univariate Analysis',
            xaxis_title=self.target,
            yaxis_title='Frequency',
            showlegend=False,
            template='plotly_white'
        )
        fig.show()

    def barGraphUnivariate(self):
        counts = self.data[self.target].value_counts()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=counts.index, y=counts.values))
        fig.update_layout(
            title='Bar Chart - Univariate Analysis',
            xaxis_title=self.target,
            yaxis_title='Count',
            template='plotly_white'
        )
        fig.show()

    def plotForMultivariate(self):
        pass

    def preprocessDataForUnivariate(self):
        print("Preprocessing data for univariate")
        dataCopy = self.data.copy()
        dataCopy = dataCopy.set_index(self.dateFeature)
        dataCopy.index = pd.to_datetime(dataCopy.index).to_period(self.seasonalPeriod)
        dataCopy[self.target] = pd.to_numeric(dataCopy[self.target], errors='coerce')
        dataCopy[self.target] = dataCopy[self.target].fillna(method="ffill")
        idx = pd.period_range(min(dataCopy.index), max(dataCopy.index))
        dataCopy = dataCopy.reindex(idx, fill_value=np.nan)
        if dataCopy.isnull().sum().sum() > 0 and self.numericImputationTarget is None:
            print("Data has missing values")
            self.numericImputationTarget = "mean"
        print("Data preprocessed")
        self.data = dataCopy

    def prereprocessDataForMultivariate(self):
        print("Preprocessing data for multivariate data")
        dataCopy = self.data.copy()
        dataCopy = dataCopy.set_index(self.dateFeature)
        dataCopy.index = pd.to_datetime(dataCopy.index).to_period(self.period)
        dataCopy.drop(self.categoricalVariables, axis=1, inplace=True)
        self.data = dataCopy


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
df = pd.read_csv(PATH, parse_dates=True)[:1000]

config = {
    "data": df,
    "target": "Daily minimum temperatures",
    "ignore_features": [],
    "numeric_imputation_target": None,
    "numeric_imputation_exogenous": None,
    "transform_target": None,
    "transform_exogenous": None,
    "scale_target": None,
    "scale_exogenous": None,
    "fe_target_rr": None,
    "fe_exogenous": None,
    "fold_strategy": "expanding",
    "fold": 3,
    "fh": 10,
    "hyperparameter_split": "all",
    "seasonal_period": None,
    "sp_detection": "auto",
    "max_sp_to_consider": 60,
    "remove_harmonics": False,
    "harmonic_order_method": "harmonic_strength",
    "coverage": 0.9,
    "use_gpu": False,
    "verbose": False,
    "profile": False,
    "univariate": False,
    "automatic_best_model": False,
    "tune_model": False,
    "model": "arima",
    "date_feature": "Date",
    "period": "D",
    "categorical_variables": [],
    "model_filepath": "timeseries.pkl",
    "plotting_period": min(100, len(df))
}

model = TimeSeriesModelling(df, config).getForecast()
