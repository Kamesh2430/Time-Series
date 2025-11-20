
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('/content/multivariate_energy_dataset.csv')

feature_columns = ['energy_consumption', 'temperature', 'humidity']
df_features = df[feature_columns]

scaler = StandardScaler()

scaled_data = scaler.fit_transform(df_features)

def create_sequences(data, lookback_window, prediction_horizon):
    X, y = [], []
    for i in range(len(data) - lookback_window - prediction_horizon + 1):
        X.append(data[i:(i + lookback_window)])
        y.append(data[i + lookback_window : i + lookback_window + prediction_horizon, 0])
    return np.array(X), np.array(y)

lookback_window = 24
prediction_horizon = 1

X, y = create_sequences(scaled_data, lookback_window, prediction_horizon)

print("Re-initialized X, y, lookback_window, prediction_horizon, feature_columns, and scaler.")

import pandas as pd

df = pd.read_csv('/content/multivariate_energy_dataset.csv')

print("First 5 rows of the DataFrame:")
print(df.head())

print("\nDataFrame Info:")
df.info()

print("\nDescriptive Statistics:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())


import numpy as np
from sklearn.preprocessing import StandardScaler

feature_columns = ['energy_consumption', 'temperature', 'humidity']
if len(feature_columns) >= 3 and len(df) >= 500:
    print(f"Dataset meets criteria: {len(feature_columns)} features and {len(df)} time steps.")
else:
    print("Dataset does NOT meet criteria (at least 3 features and 500 time steps).")

df_features = df[feature_columns]

scaler = StandardScaler()

scaled_data = scaler.fit_transform(df_features)

scaled_df = pd.DataFrame(scaled_data, columns=feature_columns)
print("\nScaled data head:")
print(scaled_df.head())

def create_sequences(data, lookback_window, prediction_horizon):
    X, y = [], []
    for i in range(len(data) - lookback_window - prediction_horizon + 1):
        X.append(data[i:(i + lookback_window)])
        y.append(data[i + lookback_window : i + lookback_window + prediction_horizon, 0]) 
    return np.array(X), np.array(y)

lookback_window = 24
prediction_horizon = 1

X, y = create_sequences(scaled_data, lookback_window, prediction_horizon)

print(f"\nShape of X (input sequences): {X.shape}")
print(f"Shape of y (target values): {y.shape}")


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
l
model = Sequential([
    Input(shape=(lookback_window, X.shape[2])),
    LSTM(units=50, activation='relu'),
    Dense(units=prediction_horizon)
])

model.compile(optimizer='adam', loss='mean_squared_error')

print("\nModel Summary:")
model.summary()


from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input

mae_scores = []
rmse_scores = []
mape_scores = []

train_size_ratio = 0.7
train_samples = int(len(X) * train_size_ratio)

print(f"Total samples: {len(X)}")
print(f"Initial training samples: {train_samples}")
print(f"Prediction horizon: {prediction_horizon}")

def build_model(lookback_window, num_features, prediction_horizon):
    model = Sequential([
        Input(shape=(lookback_window, num_features)),
        LSTM(units=50, activation='relu'),
        Dense(units=prediction_horizon)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

for i in range(train_samples, len(X) - prediction_horizon + 1, prediction_horizon):
    X_train, y_train = X[:i], y[:i]
    X_val, y_val = X[i : i + prediction_horizon], y[i : i + prediction_horizon]

    if len(X_val) < prediction_horizon:
        break 

    print(f"\nFold {len(mae_scores) + 1}:")
    print(f"  Training on samples 0 to {i-1}")
    print(f"  Validating on samples {i} to {i + prediction_horizon -1}")

    model = build_model(lookback_window, X.shape[2], prediction_horizon)


    model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)


    y_pred_scaled = model.predict(X_val, verbose=0)

    y_pred_dummy = np.zeros((y_pred_scaled.shape[0], len(feature_columns)))
    y_pred_dummy[:, 0] = y_pred_scaled.flatten()
    y_pred_original = scaler.inverse_transform(y_pred_dummy)[:, 0]

    y_val_dummy = np.zeros((y_val.shape[0], len(feature_columns)))
    y_val_dummy[:, 0] = y_val.flatten()
    y_val_original = scaler.inverse_transform(y_val_dummy)[:, 0]


    mae = mean_absolute_error(y_val_original, y_pred_original)
    rmse = np.sqrt(mean_squared_error(y_val_original, y_pred_original))

    mape = np.mean(np.abs((y_val_original - y_pred_original) / y_val_original)) * 100

    mae_scores.append(mae)
    rmse_scores.append(rmse)
    mape_scores.append(mape)

    print(f"  Fold MAE: {mae:.2f}")
    print(f"  Fold RMSE: {rmse:.2f}")
    print(f"  Fold MAPE: {mape:.2f}%")

print("\n--- Average Metrics Across All Folds ---")
print(f"Average MAE: {np.mean(mae_scores):.2f}")
print(f"Average RMSE: {np.mean(rmse_scores):.2f}")
print(f"Average MAPE: {np.mean(mape_scores):.2f}%")



import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Layer
import tensorflow.keras.backend as K

class Attention(Layer):
    def __init__(self, **kwargs):
        super(Attention, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name='attention_weight',
                                 shape=(input_shape[-1], input_shape[-1]),
                                 initializer='random_normal',
                                 trainable=True)
        self.b = self.add_weight(name='attention_bias',
                                 shape=(input_shape[-1],),
                                 initializer='zeros',
                                 trainable=True)
        self.V = self.add_weight(name='attention_vector',
                                 shape=(input_shape[-1], 1),
                                 initializer='random_normal',
                                 trainable=True)
        super(Attention, self).build(input_shape)

    def call(self, x):
        score = K.tanh(K.dot(x, self.W) + self.b)

        attention_weights = K.softmax(K.dot(score, self.V), axis=1)

        context_vector = K.sum(attention_weights * x, axis=1)

        return context_vector

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1])


inputs = Input(shape=(lookback_window, X.shape[2]))


lstm_out = LSTM(units=50, activation='relu', return_sequences=True)(inputs)
attention_out = Attention()(lstm_out)

outputs = Dense(units=prediction_horizon)(attention_out)
advanced_model = Model(inputs=inputs, outputs=outputs)

advanced_model.compile(optimizer='adam', loss='mean_squared_error')

print("\nAdvanced Model with Attention Summary:")
advanced_model.summary()


import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Layer
import tensorflow.keras.backend as K

mae_scores_advanced = []
rmse_scores_advanced = []
mape_scores_advanced = []

class Attention(Layer):
    def __init__(self, **kwargs):
        super(Attention, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name='attention_weight',
                                 shape=(input_shape[-1], input_shape[-1]),
                                 initializer='random_normal',
                                 trainable=True)
        self.b = self.add_weight(name='attention_bias',
                                 shape=(input_shape[-1],),
                                 initializer='zeros',
                                 trainable=True)
        self.V = self.add_weight(name='attention_vector',
                                 shape=(input_shape[-1], 1),
                                 initializer='random_normal',
                                 trainable=True)
        super(Attention, self).build(input_shape)

    def call(self, x):
        score = K.tanh(K.dot(x, self.W) + self.b)
        attention_weights = K.softmax(K.dot(score, self.V), axis=1)
        context_vector = K.sum(attention_weights * x, axis=1)
        return context_vector

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1])

def build_advanced_model(lookback_window, num_features, prediction_horizon):
    inputs = Input(shape=(lookback_window, num_features))
    lstm_out = LSTM(units=50, activation='relu', return_sequences=True)(inputs)
    attention_out = Attention()(lstm_out)
    outputs = Dense(units=prediction_horizon)(attention_out)
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

train_size_ratio = 0.7
train_samples = int(len(X) * train_size_ratio)

print(f"Total samples: {len(X)}")
print(f"Initial training samples: {train_samples}") 
print(f"Prediction horizon: {prediction_horizon}")

for i in range(train_samples, len(X) - prediction_horizon + 1, prediction_horizon):
    X_train, y_train = X[:i], y[:i]
    X_val, y_val = X[i : i + prediction_horizon], y[i : i + prediction_horizon]

    if len(X_val) < prediction_horizon:
        break

    print(f"\nAdvanced Model Fold {len(mae_scores_advanced) + 1}:")
    print(f"  Training on samples 0 to {i-1}")
    print(f"  Validating on samples {i} to {i + prediction_horizon -1}")

    advanced_model = build_advanced_model(lookback_window, X.shape[2], prediction_horizon)

    advanced_model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)


    y_pred_scaled = advanced_model.predict(X_val, verbose=0)


    y_pred_dummy = np.zeros((y_pred_scaled.shape[0], len(feature_columns)))
    y_pred_dummy[:, 0] = y_pred_scaled.flatten()
    y_pred_original = scaler.inverse_transform(y_pred_dummy)[:, 0]

    y_val_dummy = np.zeros((y_val.shape[0], len(feature_columns)))
    y_val_dummy[:, 0] = y_val.flatten()
    y_val_original = scaler.inverse_transform(y_val_dummy)[:, 0]

  
    mae = mean_absolute_error(y_val_original, y_pred_original)
    rmse = np.sqrt(mean_squared_error(y_val_original, y_pred_original))
    mape = np.mean(np.abs((y_val_original - y_pred_original) / y_val_original)) * 100

    mae_scores_advanced.append(mae)
    rmse_scores_advanced.append(rmse)
    mape_scores_advanced.append(mape)

    print(f"  Fold MAE: {mae:.2f}")
    print(f"  Fold RMSE: {rmse:.2f}")
    print(f"  Fold MAPE: {mape:.2f}%")

print("\n--- Average Metrics for Advanced Model Across All Folds ---")
print(f"Average MAE: {np.mean(mae_scores_advanced):.2f}")
print(f"Average RMSE: {np.mean(rmse_scores_advanced):.2f}")
print(f"Average MAPE: {np.mean(mape_scores_advanced):.2f}%")


import matplotlib.pyplot as plt
import numpy as np

avg_mae_baseline = 18.43
avg_rmse_baseline = 18.43
avg_mape_baseline = 9.27


avg_mae_advanced = 17.09
avg_rmse_advanced = 17.09
avg_mape_advanced = 8.59

print("\n--- Performance Comparison ---")
print(f"Baseline Model: Average MAE = {avg_mae_baseline:.2f}, Average RMSE = {avg_rmse_baseline:.2f}, Average MAPE = {avg_mape_baseline:.2f}%")
print(f"Advanced Model: Average MAE = {avg_mae_advanced:.2f}, Average RMSE = {avg_rmse_advanced:.2f}, Average MAPE = {avg_mape_advanced:.2f}%")

metrics = ['MAE', 'RMSE', 'MAPE']
baseline_values = [avg_mae_baseline, avg_rmse_baseline, avg_mape_baseline]
advanced_values = [avg_mae_advanced, avg_rmse_advanced, avg_mape_advanced]

x = np.arange(len(metrics)) 
width = 0.35  

fig, ax = plt.subplots(figsize=(10, 6))
rects1 = ax.bar(x - width/2, baseline_values, width, label='Baseline Model', color='skyblue')
rects2 = ax.bar(x + width/2, advanced_values, width, label='Advanced Model (with Attention)', color='lightcoral')

ax.set_ylabel('Error Value')
ax.set_title('Model Performance Comparison (MAE, RMSE, MAPE)')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.7)

def autolabel(rects):
    """Attach a text label above each bar in *rects*, displaying its height."""
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  
                    textcoords="offset points",
                    ha='center', va='bottom')

autolabel(rects1)
autolabel(rects2)

fig.tight_layout()
plt.show()

print("\nInterpretation of Comparison:")
if avg_mae_advanced < avg_mae_baseline and avg_rmse_advanced < avg_rmse_baseline and avg_mape_advanced < avg_mape_baseline:
    print("The Advanced Model with Attention generally performs better than the Baseline Model across all metrics (MAE, RMSE, MAPE).")
elif avg_mae_advanced < avg_mae_baseline or avg_rmse_advanced < avg_rmse_baseline or avg_mape_advanced < avg_mape_baseline:
    print("The Advanced Model with Attention shows mixed performance compared to the Baseline Model, with improvements in some metrics.")
else:
    print("The Advanced Model with Attention does not show significant improvement or performs worse than the Baseline Model.")


import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Layer
import tensorflow.keras.backend as K
import numpy as np
import matplotlib.pyplot as plt

class AttentionWeightsOutputLayer(Layer):
    def __init__(self, attention_W_weights, attention_b_weights, attention_V_weights, **kwargs):
        super(AttentionWeightsOutputLayer, self).__init__(**kwargs)
        self.attention_W_weights = attention_W_weights
        self.attention_b_weights = attention_b_weights
        self.attention_V_weights = attention_V_weights

    def call(self, lstm_output):
        score = K.tanh(tf.linalg.matmul(lstm_output, self.attention_W_weights) + self.attention_b_weights)
        attention_weights = K.softmax(tf.linalg.matmul(score, self.attention_V_weights), axis=1)
        return attention_weights

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[1], 1)

def get_attention_extractor_model(trained_model):
    lstm_layer = None
    attention_layer = None

    for layer in trained_model.layers:
        if isinstance(layer, LSTM):
            lstm_layer = layer
        elif isinstance(layer, Attention):
            attention_layer = layer

    if not (lstm_layer and attention_layer):
        raise ValueError("Could not find LSTM and Attention layers in the trained model.")

    attention_W_trained = attention_layer.get_weights()[0]
    attention_b_trained = attention_layer.get_weights()[1]
    attention_V_trained = attention_layer.get_weights()[2]

    extractor_inputs = Input(shape=trained_model.input_shape[1:])

    cloned_lstm_layer = LSTM.from_config(lstm_layer.get_config())
    _ = cloned_lstm_layer(tf.zeros((1, *trained_model.input_shape[1:])))
    cloned_lstm_layer.set_weights(lstm_layer.get_weights())


    lstm_output_for_extractor = cloned_lstm_layer(extractor_inputs)

    attention_weights_output_layer = AttentionWeightsOutputLayer(
        attention_W_weights=attention_W_trained,
        attention_b_weights=attention_b_trained,
        attention_V_weights=attention_V_trained,
        name='attention_weights_output'
    )

    attention_weights_output = attention_weights_output_layer(lstm_output_for_extractor)

  
    attention_extractor = Model(inputs=extractor_inputs, outputs=attention_weights_output)
    return attention_extractor


attention_extractor = get_attention_extractor_model(advanced_model)

num_samples_to_visualize = 3


if len(X_val) == 0: 
    print("Warning: X_val from last fold is empty. Using first few samples from overall X for visualization.")
    sample_indices = np.random.choice(len(X), num_samples_to_visualize, replace=False)
    X_samples = X[sample_indices]
    y_actual_samples = scaler.inverse_transform(np.c_[y[sample_indices].flatten(), np.zeros((len(sample_indices), len(feature_columns) - 1))])[:, 0]
else:

    sample_indices = np.arange(min(num_samples_to_visualize, len(X_val)))
    X_samples = X_val[sample_indices]

    y_actual_samples = y_val_original[sample_indices]

attention_weights_raw = attention_extractor.predict(X_samples, verbose=0)

y_pred_scaled_samples = advanced_model.predict(X_samples, verbose=0)

y_pred_dummy_samples = np.zeros((y_pred_scaled_samples.shape[0], len(feature_columns)))
y_pred_dummy_samples[:, 0] = y_pred_scaled_samples.flatten()
y_pred_original_samples = scaler.inverse_transform(y_pred_dummy_samples)[:, 0]

print("\n--- Visualizing Attention Weights for Selected Samples ---")
for j in range(len(X_samples)):
    print(f"\nSample {j+1}:")
    print(f"  Actual Energy Consumption: {y_actual_samples[j]:.2f}")
    print(f"  Predicted Energy Consumption: {y_pred_original_samples[j]:.2f}")

    weights = attention_weights_raw[j].flatten() 

    plt.figure(figsize=(14, 5))
    plt.bar(range(lookback_window), weights, color='skyblue')
    plt.title(f'Attention Weights for Sample {j+1} Across {lookback_window} Time Steps')
    plt.xlabel('Time Step in Lookback Window (t-N to t-1)')
    plt.ylabel('Attention Weight')

    tick_labels = [f't-{lookback_window - k}' for k in range(lookback_window)]
    plt.xticks(range(lookback_window), tick_labels, rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
    most_important_step_idx = np.argmax(weights)
    print(f"  Interpretation: The model placed the highest attention (weight: {weights[most_important_step_idx]:.2f}) on the input at time step 't-{lookback_window - most_important_step_idx}'. This indicates that the input value at this specific past moment was most influential for the current prediction.")
    print(f"  (Higher weights indicate greater influence of that past time step on the current prediction.)")

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Layer
import tensorflow.keras.backend as K
import numpy as np
import matplotlib.pyplot as plt

class Attention(Layer):
    def __init__(self, **kwargs):
        super(Attention, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name='attention_weight',
                                 shape=(input_shape[-1], input_shape[-1]),
                                 initializer='random_normal',
                                 trainable=True)
        self.b = self.add_weight(name='attention_bias',
                                 shape=(input_shape[-1],),
                                 initializer='zeros',
                                 trainable=True)
        self.V = self.add_weight(name='attention_vector',
                                 shape=(input_shape[-1], 1),
                                 initializer='random_normal',
                                 trainable=True)
        super(Attention, self).build(input_shape)

    def call(self, x):
        score = K.tanh(K.dot(x, self.W) + self.b)
        attention_weights = K.softmax(K.dot(score, self.V), axis=1)
        context_vector = K.sum(attention_weights * x, axis=1)
        return context_vector

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1])

class AttentionWeightsOutputLayer(Layer):
    def __init__(self, attention_W_weights, attention_b_weights, attention_V_weights, **kwargs):
        super(AttentionWeightsOutputLayer, self).__init__(**kwargs)
        self.attention_W_weights = attention_W_weights
        self.attention_b_weights = attention_b_weights
        self.attention_V_weights = attention_V_weights

    def call(self, lstm_output):
        score = K.tanh(tf.linalg.matmul(lstm_output, self.attention_W_weights) + self.attention_b_weights)
        attention_weights = K.softmax(tf.linalg.matmul(score, self.attention_V_weights), axis=1)
        return attention_weights

    def compute_output_shape(self, input_shape):
 
        return (input_shape[0], input_shape[1], 1)


def get_attention_extractor_model(trained_model):

    lstm_layer = None
    attention_layer = None

    for layer in trained_model.layers:
        if layer.__class__.__name__ == 'LSTM':
            lstm_layer = layer
        elif layer.__class__.__name__ == 'Attention':
            attention_layer = layer

    if not (lstm_layer and attention_layer):
        raise ValueError("Could not find LSTM and Attention layers in the trained model.")

    attention_W_trained = attention_layer.get_weights()[0]
    attention_b_trained = attention_layer.get_weights()[1]
    attention_V_trained = attention_layer.get_weights()[2]


    extractor_inputs = Input(shape=trained_model.input_shape[1:])

    cloned_lstm_layer = LSTM.from_config(lstm_layer.get_config())
  
    dummy_lstm_input_shape = (1, trained_model.input_shape[1], trained_model.input_shape[2])
    _ = cloned_lstm_layer(tf.zeros(dummy_lstm_input_shape)) 
    cloned_lstm_layer.set_weights(lstm_layer.get_weights())

    lstm_output_for_extractor = cloned_lstm_layer(extractor_inputs)

    attention_weights_output_layer = AttentionWeightsOutputLayer(
        attention_W_weights=attention_W_trained,
        attention_b_weights=attention_b_trained,
        attention_V_weights=attention_V_trained,
        name='attention_weights_output'
    )

    attention_weights_output = attention_weights_output_layer(lstm_output_for_extractor)

    attention_extractor = Model(inputs=extractor_inputs, outputs=attention_weights_output)
    return attention_extractor

attention_extractor = get_attention_extractor_model(advanced_model)

num_samples_to_visualize = 3

sample_indices = np.random.choice(len(X), num_samples_to_visualize, replace=False)
X_samples = X[sample_indices]

y_actual_samples_scaled = y[sample_indices]
y_actual_dummy_samples = np.zeros((y_actual_samples_scaled.shape[0], len(feature_columns)))
y_actual_dummy_samples[:, 0] = y_actual_samples_scaled.flatten()
y_actual_original_samples = scaler.inverse_transform(y_actual_dummy_samples)[:, 0]

attention_weights_raw = attention_extractor.predict(X_samples, verbose=0)
y_pred_scaled_samples = advanced_model.predict(X_samples, verbose=0)

y_pred_dummy_samples = np.zeros((y_pred_scaled_samples.shape[0], len(feature_columns)))
y_pred_dummy_samples[:, 0] = y_pred_scaled_samples.flatten()
y_pred_original_samples = scaler.inverse_transform(y_pred_dummy_samples)[:, 0]

print("\n--- Visualizing Attention Weights for Selected Samples ---")
for j in range(len(X_samples)):
    print(f"\nSample {j+1}:")
    print(f"  Actual Energy Consumption: {y_actual_original_samples[j]:.2f}")
    print(f"  Predicted Energy Consumption: {y_pred_original_samples[j]:.2f}")

    weights = attention_weights_raw[j].flatten() 

    plt.figure(figsize=(14, 5))
    plt.bar(range(lookback_window), weights, color='skyblue')
    plt.title(f'Attention Weights for Sample {j+1} Across {lookback_window} Time Steps')
    plt.xlabel('Time Step in Lookback Window (t-N to t-1)')
    plt.ylabel('Attention Weight')
    tick_labels = [f't-{lookback_window - k}' for k in range(lookback_window)]
    plt.xticks(range(lookback_window), tick_labels, rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

    most_important_step_idx = np.argmax(weights)
    print(f"  Interpretation: The model placed the highest attention (weight: {weights[most_important_step_idx]:.2f}) on the input at time step 't-{lookback_window - most_important_step_idx}'. This indicates that the input value at this specific past moment was most influential for the current prediction.")
    print(f"  (Higher weights indicate greater influence of that past time step on the current prediction.)")

print("\n--- General Interpretation of Attention Weights ---")
print("The visualizations show that the attention mechanism allows the model to dynamically weigh the importance of different past time steps when making a prediction. Often, the model assigns higher weights to recent past observations (e.g., t-1, t-2) or specific periodic patterns (e.g., t-24 if data is hourly and exhibits daily seasonality). This indicates that the model learns to focus on the most relevant historical information, which can lead to improved forecasting performance and provides valuable insights into the temporal dependencies captured by the model.")

