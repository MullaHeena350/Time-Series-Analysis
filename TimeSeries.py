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


def replaceInvalidValues(data):
    if isinstance(data, dict):
        return {key: replaceInvalidValues(value) for key, value in data.items()}
    elif isinstance(data, list):
        return [replaceInvalidValues(element) for element in data]
    elif isinstance(data, float):
        if math.isnan(data):
            return None
        elif data == float("inf"):
            return "Infinity"
        elif data == float("-inf"):
            return "-Infinity"
    elif isinstance(data, str) and data.lower() == "nan":
        return None
    return data


class TimeSeriesModelling:
    def __init__(self,data,config):
        # set all the variables here
        # print(config)
        self.data=data
        self.target=config.get("target",None)
        self.ignore_features=config.get("ignore_features",[])
        self.numeric_imputation_target=config.get("numeric_imputation_target",None)
        self.numeric_imputation_exogenous=config.get("numeric_imputation_exogenous",None)
        self.transform_target=config.get("transform_target",None)
        self.transform_exogenous=config.get("transform_exogenous",None)
        self.scale_target=config.get("scale_target",None)
        self.scale_exogenous=config.get("scale_exogenous",None)
        self.fe_target_rr=config.get("fe_target_rr",None)
        self.fe_exogenous=config.get("fe_exogenous",None)
        self.fold_strategy=config.get("fold_strategy","expanding")
        self.fold=config.get("fold",3)
        self.fh=config["fh"]
        self.hyperparameter_split=config.get("hyperparameter_split","all")
        # self.ignore_seasonality=config.get("ignore_seasonality",False)
        self.seasonal_period=config.get("seasonal_period",None)
        self.sp_detection=config.get("sp_detection","auto")
        self.max_sp_to_consider=config.get("max_sp_to_consider",60)
        self.remove_harmonics=config.get("remove_harmonics",False)
        self.harmonic_order_method=config.get("harmonic_order_method",None)
        self.coverage=config.get("coverage",0.9)
        # self.enforce_exogenus=config.get("enforce_exogenus",False)
        self.use_gpu=config.get("use_gpu",False)
        self.verbose=config.get("verbose",False)
        self.profile=config.get("profile",False)
        self.univariate=config.get("univariate",False)
        self.automatic_best_model=config.get("automatic_best_model",False)
        self.tune_model=config.get("tune_model",False)
        self.model=config.get("model",None)
        self.modelComparisionTable=None
        self.date_feature=config.get("date_feature",None)
        self.seasonal_period=config.get("period",None)
        self.categorical_variables=config.get("categorical_variables",[])
        self.plotting_period=config.get("plotting_period",min(len(data),100))
        self.results={}

    # Change to camel case
    def fit_for_univariate(self):
        try:
            self.preprocess_data_for_univariate()
            setup(data=self.data,target=self.target,ignore_features=self.ignore_features,numeric_imputation_target=self.numeric_imputation_target,numeric_imputation_exogenous=self.numeric_imputation_exogenous,transform_target=self.transform_target,transform_exogenous=self.transform_exogenous,scale_target=self.scale_target,scale_exogenous=self.scale_exogenous,fe_target_rr=self.fe_target_rr,fe_exogenous=self.fe_exogenous,fold_strategy=self.fold_strategy,fold=self.fold,fh=self.fh,hyperparameter_split=self.hyperparameter_split,seasonal_period=self.seasonal_period,sp_detection=self.sp_detection,max_sp_to_consider=self.max_sp_to_consider,remove_harmonics=self.remove_harmonics,harmonic_order_method=self.harmonic_order_method,coverage=self.coverage,use_gpu=self.use_gpu,verbose=self.verbose,profile=self.profile,n_jobs=-1)
        except Exception as e:  
            return print(f"Exception in setup of the model:{e}")
        try:
            if(self.automatic_best_model):
                print("Automatic best model selection")
                best_model=compare_models(verbose=True)
                self.modelComparisionTable=pull()
            else:
                print("Creating model as specified by the user")
                best_model=create_model(self.model,verbose=True)
            if(self.tune_model):
                print("Tuning the model")
                best_model=tune_model(best_model,verbose=True)
            final_model=finalize_model(best_model)
            print("Model made")
            self.model=final_model
            print(self.model)
        except Exception as e:
            self.model=None
            print(f"Exception in model creation and training initializing model to none:{e}")
        try:
            print("Saving model")
            tqdm(save_model(self.model,"model"))
        except Exception as e:
            print(f"Exception in saving model:{e}")

        actual_model = (
            self.model.steps[-1][1] if isinstance(self.model, Pipeline) else self.model
        )
        model_scores = pull()
        result = {
            'actualModelName': actual_model.__class__.__name__,
            'crossValidatedScores': model_scores.to_json(orient='records'),
        }
        print(result)

    def fit_for_multivariate(self):
        self.prereprocess_data_for_multivariate()
        model=VAR(endog=self.data)
        model_fit=model.fit()
        # print(self.data[-self.fh :])
        predictions=model_fit.forecast(self.data[-self.fh :].values, self.fh)
        print(predictions)
        self.model=model_fit
        print("Saving Model")
        try:
            tqdm(pickle.dump(model_fit, open("model.pkl", "wb")))
        except Exception as e:
            print(f"Exception in saving model:{e}")
    
    def predict_univariate(self):
        pred=predict_model(self.model,fh=self.fh)
        return pred
    
    def predict_multivariate(self):
        pred=self.model.forecast(self.data[-self.fh :].values, self.fh)
        return pred

    def get_forecast(self):
        predictions=None
        if(len(self.data.columns)==2):
            self.fit_for_univariate()
            predictions=self.predict_univariate()
            self.plot_for_univariate()
        else:
            self.fit_for_multivariate()
            predictions=self.predict_multivariate()
        print(len(predictions))

    def plot_for_univariate(self):
        pass

    def plot_for_multivariate(self):
        pass

    def preprocess_data_for_univariate(self):
        print("Preprocessing data for univariate")
        data_copy=self.data.copy()
        data_copy=data_copy.set_index(self.date_feature)
        data_copy.index=pd.to_datetime(data_copy.index).to_period(self.seasonal_period)
        data_copy[self.target]=pd.to_numeric(data_copy[self.target],errors='coerce')
        data_copy[self.target] = data_copy[self.target].fillna(
            method="ffill"
        )
        idx = pd.period_range(min(data_copy.index), max(data_copy.index))
        data_copy = data_copy.reindex(idx, fill_value=np.nan)
        if (
            data_copy.isnull().sum().sum() > 0
            and self.numeric_imputation_target is None
        ):
            print("Data has missing values")
            self.numeric_imputation_target="mean"
        print("Data preprocessed")
        # print(data_copy.describe())
        self.data=data_copy

    def prereprocess_data_for_multivariate(self):
        print("Preprocessing data for multivariate data")
        data_copy = self.data.copy()
        data_copy = data_copy.set_index(self.date_feature)
        data_copy.index = pd.to_datetime(data_copy.index).to_period(self.period)
        data_copy.drop(self.categorical_variables,axis=1,inplace=True)
        # data_copy[self.target] = pd.to_numeric(data_copy[self.target], errors="coerce")
        # data_copy[self.target] = data_copy[self.target].fillna(method="ffill")
        # idx = pd.period_range(min(data_copy.index), max(data_copy.index))
        # data_copy = data_copy.reindex(idx, fill_value=np.nan)
        # cols = data_copy.columns
        # for j in cols:
        #     for i in range(0, len(data_copy)):
        #         if data_copy[j][i] == np.nan:
        #             data_copy[j][i] = data_copy[j][i - 1]
        self.data=data_copy


class TimeSeriesModelPredictor(TimeSeriesModelling):
    def __init__(self,data,config):

        self.model_filepath=config.get("model_filepath")
        if not self.model_filepath:
            raise ValueError(
                "Model filepath must be provided in the config dictionary."
            )
        self.data = data
        self.date_feature = config.get("date_feature", None)
        self.target=config.get("target",None)
        self.period=config.get("period",None)
        self.fh=config.get("fh",10)

    def predict_univariate(self):
        model = load_model(self.model_filepath)
        predictions = predict_model(model, fh=self.fh)
        return predictions

    def predict_multivariate(self):
        TimeSeriesModelling.prereprocess_data_for_multivariate(self)
        model = pickle.load(open(self.model_filepath, "rb"))
        model_fit = model
        predictions = model_fit.forecast(self.data[-self.fh :].values, self.fh)
        return predictions


PATH = "daily-minimum-temperatures-in-me.csv"
df=pd.read_csv(PATH,parse_dates=True)[:1000]
# print(pd.read_csv(PATH,parse_dates=True).iloc[100:110])

config = {
    "data": df,
    "target": "Daily minimum temperatures",
    "ignore_features": [],
    # “drift”, “linear”, “nearest”, “mean”, “median”, “backfill”, “bfill”, “pad”, “ffill”, “random”
    "numeric_imputation_target": None,
    # “drift”, “linear”, “nearest”, “mean”, “median”, “backfill”, “bfill”, “pad”, “ffill”, “random”
    "numeric_imputation_exogenous": None,
    # “box-cox”, “log”, “sqrt”, “exp”, “cos”
    "transform_target": None,
    # “box-cox”, “log”, “sqrt”, “exp”, “cos”
    "transform_exogenous": None,
    # “zscore”, “minmax”, “maxabs”, “robust”
    "scale_target": None,
    # “zscore”, “minmax”, “maxabs”, “robust”
    "scale_exogenous": None,
    # Have to study more
    "fe_target_rr": None,
    # Have to study more
    "fe_exogenous": None,
    # """
    # Choice of cross validation strategy. Possible values are:
    # 'expanding'
    # 'rolling' (same as/aliased to 'expanding')
    # 'sliding'
    # You can also pass an sktime compatible cross validation object such as SlidingWindowSplitter or ExpandingWindowSplitter. In this case, the fold and fh parameters will be ignored and these values will be extracted from the fold_strategy object directly.
    # """
    "fold_strategy": "expanding",
    "fold": 3,
    # Forecast horizon
    # """
    # The forecast horizon to be used for forecasting. Default is set to 1 i.e. forecast one point ahead. Valid options are: (1) Integer: When integer is passed it means N continuous points in
    # the future without any gap.
    # List or np.array: Indicates points to predict in the future. e.g. fh = [1, 2, 3, 4] or np.arange(1, 5) will predict 4 points in the future.
    # If you want to forecast values with gaps, you can pass an list or array with gaps. e.g. np.arange([13, 25]) will skip the first 12 future points and forecast from the 13th point till the 24th point ahead (note in numpy right value is inclusive and left is exclusive).
    # Can also be a sktime compatible ForecastingHorizon object.
    # If fh = None, then fold_strategy must be a sktime compatible cross validation object. In this case, fh is derived from this object.
    # """
    "fh": 10,
    # "all","train"
    "hyperparameter_split": "all",
    # Seasonality test
    # "ignore_seasonality": False,
    # Seasonal periods to use when performing seasonality checks
    "seasonal_period": None,
    # If seasonal_period is None, then this parameter determines the algorithm to use to detect the seasonal periods to use in the models.
    "sp_detection": "auto",
    # Max period to consider when detecting seasonal periods
    "max_sp_to_consider": 60,
    # Should harmonics be removed when considering what seasonal periods to use for modeling.
    "remove_harmonics": False,
    # works when remove_harmonics is True “harmonic_strength”, “harmonic_max” or “raw_strength"
    "harmonic_order_method": "harmonic_strength",
    # applicable to models that support prediction intervals
    "coverage": 0.9,
    # When set to True and the data includes exogenous variables, only models that support exogenous variables are loaded in the environment
    # "enforce_exogenus": False,
    "use_gpu": False,
    "verbose": False,
    # Interactive EDA chart
    "profile": False,
    "univariate": False,
    "automatic_best_model": False,
    "tune_model": False,
    "model": "arima",
    "date_feature": "Date",
    # D,M,Y,B
    "period": "D",
    "categorical_variables": ['Holiday_ID', 'holiday', 'school'],
    "model_filepath": "model.pkl",
    "plotting_period":min(100,len(df))
}

# print(TimeSeriesModelPredictor(df,config).predict_multivariate())

model=TimeSeriesModelling(df,config).get_forecast()
