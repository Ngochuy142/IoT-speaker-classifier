from pydub import AudioSegment
import os
import numpy as np
import parselmouth
from scipy import stats
import pandas as pd
import warnings
import seaborn as sns
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import cross_val_score
import missingno as msgn
from sklearn import linear_model
import joblib
from sklearn.metrics import *
import argparse
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from scipy.interpolate import UnivariateSpline
from matplotlib import pyplot as plt
#import pandas_profiling
warnings.filterwarnings('ignore')
pd.set_option('display.max_columns',None)

# model
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# audio
from IPython.display import Audio, display


import glob
import shutil
import librosa
from tqdm import tqdm

import pyaudio
import wave
from sys import byteorder
from array import array
from struct import pack

