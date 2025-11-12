import dash
from dash import dcc, html
from dash.dependencies import Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots # Import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta # --- IMPORT TIMEDELTA ---
import random
from io import StringIO
from utils import *
import talib 
import joblib 
import lightgbm as lgb

# --- Initialize the Dash App ---
app = dash.Dash(__name__, external_stylesheets=['https://codepen.io/chriddyp/pen/bWLwgP.css'])
server = app.server
app.title = "NVDA Next Minute Forecast"

# --- ADDED: Load the Model Globally ---
try:
    loaded_model = joblib.load("best_model_lgbm_nvda_technical_16.joblib")
    print("Model best_model_lgbm_nvda_technical_16.joblib loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    print("WARNING: Model not found. Falling back to random predictions.")
    loaded_model = None
# --- END ADDED BLOCK ---


# --- App Styling ---
# We'll use inline styles for layout and theming.
STYLES = {
    'body': {
        'backgroundColor': '#161A22',
        'color': '#FAFAFA',
        'fontFamily': '"Inter", sans-serif',
        'display': 'flex',
        'flexDirection': 'row',
        'height': '100vh',
        'width': '100vw',
        'margin': 0,
    },
    'sidebar': {
        'flex': '0 0 320px',
        'padding': '20px',
        'backgroundColor': '#1E212A',
        'borderRight': '1px solid #3A3F50',
        'overflowY': 'auto',
    },
    'main_content': {
        'flex': '1',
        'display': 'flex',
        'flexDirection': 'column',
        'padding': '20px',
        'height': '100vh',
    },
    'graph_container': {
        'flex': '1',
        'backgroundColor': '#1E212A',
        'padding': '20px',
        'borderRadius': '10px',
        'display': 'flex',
        'flexDirection': 'column',
    },
    'result_container': {
        'flex': '0 0 200px',
        'backgroundColor': '#1E212A',
        'marginTop': '20px',
        'borderRadius': '10px',
        'display': 'flex',
        'flexDirection': 'column',
        'alignItems': 'center',
        'justifyContent': 'center',
    },
    'h2': {
        'color': '#FFFFFF',
        'borderBottom': '1px solid #3A3F50',
        'paddingBottom': '10px',
    },
    'h3': {
        'color': '#FAFAFA',
        'margin': '10px 0',
    },
    'history_table': {
        'width': '100%',
        'borderCollapse': 'collapse',
    },
    'history_th': {
        'textAlign': 'left',
        'padding': '8px',
        'borderBottom': '1px solid #3A3F50',
        'color': '#AAAAAA',
    },
    'history_td': {
        'textAlign': 'left',
        'padding': '8px',
    },
    # --- STYLES FOR RESULTS ---
    'prediction_up': {'color': '#2ECC71'},
    'prediction_down': {'color': '#E74C3C'},
    'result_correct': {'color': '#2ECC71', 'fontWeight': 'bold'},
    'result_incorrect': {'color': '#E74C3C', 'fontWeight': 'bold'},
    'result_pending': {'color': '#9CA3AF', 'fontStyle': 'italic'},
    
    'result_arrow_up': {
        'fontSize': '80px',
        'color': '#2ECC71',
        'lineHeight': '1',
    },
    'result_arrow_down': {
        'fontSize': '80px',
        'color': '#E74C3C',
        'lineHeight': '1',
    },
    'result_text': {
        'fontSize': '24px',
        'fontWeight': 'bold',
    },
}

# --- UPDATED HELPER FUNCTION ---
def generate_history_table(history_log):
    """
    Generates an HTML Table from the new history log structure.
    """
    rows = []
    for entry in reversed(history_log): # Show newest first
        
        # Style for Prediction column
        if entry['prediction'] == 'UP':
            pred_style = {**STYLES['history_td'], **STYLES['prediction_up']}
        else:
            pred_style = {**STYLES['history_td'], **STYLES['prediction_down']}
            
        # --- REMOVED: Style for Result column ---

        rows.append(html.Tr([
            html.Td(entry['timestamp'], style=STYLES['history_td']),
            html.Td(entry['prediction'], style=pred_style),
            # --- REMOVED: Result Td ---
        ]))
    
    return html.Table([
        html.Thead(html.Tr([
            html.Th("Time", style=STYLES['history_th']),
            html.Th("Prediction", style=STYLES['history_th']),
            # --- REMOVED: Result Th ---
        ])),
        html.Tbody(rows)
    ], style=STYLES['history_table'])

# --- NEW Candlestick Graph Function ---
def create_price_graph(df, history_log): # --- REMOVED ARROW LOGIC ---
    """Creates the Plotly Figure for the price and volume graph."""
    
    # --- REMOVED: All arrow processing logic ---

    # Create a subplot figure with 2 rows
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=('NVDA Price (OHLC)', 'Stochastic Oscillator'), # --- UPDATED TITLE ---
        row_heights=[0.7, 0.3] # 70% for price, 30% for volume
    )
    
    # Add Candlestick trace
    fig.add_trace(go.Candlestick(
        x=df['time'],
        open=df['nvda_open'],
        high=df['nvda_high'],
        low=df['nvda_low'],
        close=df['nvda_close'],
        name='OHLC'
    ), row=1, col=1)
    
    # --- REMOVED: All fig.add_trace(go.Scatter(...)) for arrows ---
    
    # --- ADDED STOCHASTIC TRACES ---
    fig.add_trace(go.Scatter(
        x=df['time'],
        y=df['stoch_k'],
        name='Stoch %K',
        line={'color': '#1E90FF', 'width': 1.5}
    ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=df['time'],
        y=df['stoch_d'],
        name='Stoch %D',
        line={'color': '#FF8F00', 'width': 1.5, 'dash': 'dash'}
    ), row=2, col=1)
    # --- END ADDED BLOCK ---
    
    # Update layout
    fig.update_layout(
        title="Live NVDA Price",
        template='plotly_dark',
        plot_bgcolor='#1E212A',
        paper_bgcolor='#1E212A',
        xaxis_rangeslider_visible=False, # Hide range slider
        margin={'l': 40, 'r': 20, 't': 40, 'b': 20},
        
        # Style y-axis
        yaxis1_title="Price ($USD)",
        yaxis2_title="Stochastic", # --- UPDATED TITLE ---
    )
    
    # Update x-axis to not show title (since it's shared)
    fig.update_xaxes(title_text="", row=1, col=1)
    fig.update_xaxes(title_text="Time", row=2, col=1)
    
    return fig

# --- UPDATED Initial Data ---
initial_prices_df = getData(100) 

# --- FIXED TALIB CALL AND ORDER ---
initial_prices_df["stoch_k"], initial_prices_df["stoch_d"] = talib.STOCH(
        initial_prices_df['nvda_high'],
        initial_prices_df['nvda_low'],
        initial_prices_df['nvda_close'],
        fastk_period=14,
        slowk_period=3,
        slowd_period=3,
    )

# --- ADDED: Ensure 'time' column exists and is parsed ---
if not 'time' in initial_prices_df.columns:
    initial_prices_df = initial_prices_df.reset_index().rename(columns={'timestamp': 'time'})
initial_prices_df['time'] = pd.to_datetime(initial_prices_df['time'])
# --- END ADDED BLOCK ---

# --- Create a dummy initial history entry ---
# Get the latest time from the initial data
latest_initial_time = initial_prices_df['time'].iloc[-1]

initial_history = [
    {
        'timestamp': (latest_initial_time - timedelta(minutes=10)).strftime('%Y-%m-%d %H:%M:%S'), # 10 mins before latest data
        'prediction': 'UP',
        'price_at_prediction': initial_prices_df['nvda_close'].iloc[-2], # Price from 10 mins ago
        'prediction_for_time': latest_initial_time.isoformat(), # Predicts for the latest data point
        'status': 'Pending'
    }
]

# --- App Layout ---
app.layout = html.Div(style=STYLES['body'], children=[
    
    # --- Left Sidebar (History) ---
    html.Div(id='sidebar', style=STYLES['sidebar'], children=[
        html.H2("Forecast History", style=STYLES['h2']),
        html.Div(id='history-log', children=generate_history_table(initial_history))
    ]),
    
    # --- Main Content (Graph + Result) ---
    html.Div(id='main-content', style=STYLES['main_content'], children=[
        
        # --- Center Graph ---
        html.Div(id='graph-container', style=STYLES['graph_container'], children=[
            dcc.Graph(
                id='price-graph',
                figure=create_price_graph(initial_prices_df, initial_history), # --- UPDATED CALL ---
                style={'height': '100%', 'width': '100%'},
                config={'responsive': True}
            )
        ]),
        
        # --- Bottom Result ---
        html.Div(id='result-container', style=STYLES['result_container'], children=[
            html.H3("AI Forecast: Next 1-hour Price Will Go"), # --- UPDATED TEXT ---
            html.Div(id='forecast-result')
        ]),
    ]),
    
    # --- Data Storage and Timer ---
    dcc.Interval(
        id='update-interval',
        interval=1 * 60 * 1000, # 1 minute --- UPDATED INTERVAL ---
        n_intervals=0
    ),
    dcc.Store(id='price-data-store', data=initial_prices_df.to_json(date_format='iso')),
    dcc.Store(id='history-log-store', data=initial_history),
])


# --- UPDATED Callbacks for Live Updates ---

@app.callback(
    [Output('price-graph', 'figure'),
     Output('forecast-result', 'children'),
     Output('history-log', 'children'),
     Output('price-data-store', 'data'),
     Output('history-log-store', 'data')],
    [Input('update-interval', 'n_intervals')],
    [State('price-data-store', 'data'),
     State('history-log-store', 'data')]
)
def update_data(n, price_data_json, history_log):
    
    # --- 0. GUARD CLAUSE ---
    if not price_data_json or not history_log:
        return (
            dash.no_update, 
            dash.no_update, 
            dash.no_update, 
            dash.no_update, 
            dash.no_update
        )
    
    # --- 1. Load data and get current state ---
    current_time = datetime.now()
    new_history_log = history_log

    # --- 2. Get New Data from getData() ---
    df = getData(100)
    # Ensure 'time' column exists and is parsed
    if not 'time' in df.columns:
        df = df.reset_index().rename(columns={'timestamp': 'time'})
    df['time'] = pd.to_datetime(df['time'])
    
    # --- ADDED: Calculate Stochastic for new data ---
    df["stoch_k"], df["stoch_d"] = talib.STOCH(
        df['nvda_high'],
        df['nvda_low'],
        df['nvda_close'],
        fastk_period=14,
        slowk_period=3,
        slowd_period=3,
    )
    # --- END ADDED BLOCK ---

    # Get latest info from the new DataFrame
    latest_time = df['time'].iloc[-1]
    latest_close = df['nvda_close'].iloc[-1]

    # --- 3. (MOVED) Resolve Old "Pending" Predictions ---
    # THIS SECTION IS MOVED TO STEP 5
    

    # --- 4. (MOVED) Update graph with new data ---
    # THIS SECTION IS MOVED TO STEP 6

    
    # --- 5. Generate NEW Forecasts (Batch of 16) ---
    
    # --- ADDED: Model Prediction Logic (Batch) ---
    new_forecast = 'UP' # Default
    
    try:
        if loaded_model:
            # 1. Prepare features (must match model training)
            features_df = df[["nvda_close", "nvda_volume","stoch_k"]]
            
            # 2. Flatten data using the function from utils.py
            flattened_df = flatten_windowed_data(features_df, 16)
            
            # 3. Get the *last 16 rows* for batch prediction
            input_data = flattened_df.iloc[-16:] 
            
            # 4. Get the corresponding original data rows
            data_to_correlate = df.iloc[-16:]
            
            # 5. Predict in a batch
            all_predictions = loaded_model.predict(input_data)
            
            print(f"Generated {len(all_predictions)} batch predictions.")
            
            # 6. Create a set of existing timestamps for duplicate checking
            existing_timestamps = {entry['timestamp'] for entry in new_history_log}
            
            # 7. Loop through predictions and add to history
            for i in range(len(all_predictions)):
                prediction_value = all_predictions[i]
                new_forecast = 'UP' if prediction_value == 1 else 'DOWN'
                
                # Get data from the corresponding original row
                corresponding_data_row = data_to_correlate.iloc[i]
                entry_time = corresponding_data_row['time']
                entry_price = corresponding_data_row['nvda_close']
                
                # Create the new history entry
                new_prediction_entry = {
                    'timestamp': entry_time.strftime('%Y-%m-%d %H:%M:%S'),
                    'prediction': new_forecast,
                    'price_at_prediction': entry_price,
                    'prediction_for_time': (entry_time + timedelta(minutes=10)).isoformat(),
                    'status': 'Pending' # Add as Pending first
                }
                
                # --- DUPLICATE CHECK ---
                if new_prediction_entry['timestamp'] not in existing_timestamps:
                    new_history_log.append(new_prediction_entry)
                    existing_timestamps.add(new_prediction_entry['timestamp']) # Add to set
                
        else:
            raise Exception("Model not loaded")
            
    except Exception as e:
        print(f"Model batch prediction failed: {e}. Falling back to random for single entry.")
        # Fallback to single random prediction if batch fails
        new_forecast = random.choice(['UP', 'DOWN'])
        new_prediction_entry = {
            'timestamp': latest_time.strftime('%Y-%m-%d %H:%M:%S'),
            'prediction': new_forecast,
            'price_at_prediction': latest_close,
            'prediction_for_time': (latest_time + timedelta(minutes=10)).isoformat(),
            'status': 'Pending'
        }
        if new_prediction_entry['timestamp'] not in {entry['timestamp'] for entry in new_history_log}:
            new_history_log.append(new_prediction_entry)
    # --- END MODIFIED BLOCK ---


    # --- 3. (MOVED HERE) Resolve ALL "Pending" Predictions ---
    # Now, check ALL pending entries (including the new ones) against the df
    
    # --- NEW: Create a quick lookup for price at a specific time ---
    # Set 'time' as index for easy .loc lookup and sort it
    df_for_lookup = df.set_index('time').sort_index()
    
    for entry in new_history_log:
        if entry['status'] == 'Pending':
            prediction_for_time = datetime.fromisoformat(entry['prediction_for_time'])
            
            # Check if the prediction's time is *within the data we just fetched*
            if prediction_for_time <= latest_time: # Check against latest_time
                price_at_prediction = entry['price_at_prediction']
                
                # --- MODIFIED LOGIC ---
                # Find the *actual* closing price at the time the prediction was for
                try:
                    # Find the last price *at or before* the prediction time
                    price_at_target_series = df_for_lookup.asof(prediction_for_time)
                    
                    # Check if asof() returned NaN (i.e., time was before start of df)
                    if not isinstance(price_at_target_series, pd.Series):
                        print(f"Could not find price for {prediction_for_time}. Data may be too old. Skipping.")
                        continue # Leave as Pending, data not available

                    actual_close_at_time = price_at_target_series['nvda_close']
                    
                    # Check if 'nvda_close' itself was NaN
                    if pd.isna(actual_close_at_time):
                        print(f"Found row for {prediction_for_time}, but price is NaN. Skipping.")
                        continue # Leave as Pending

                except Exception as e:
                    # If 'asof' fails for some other reason
                    print(f"Error resolving price for {prediction_for_time}: {e}")
                    continue # Skip and leave pending
                # --- END MODIFIED LOGIC ---

                # Determine actual result based on the found close price
                actual_result = "UP" if actual_close_at_time > price_at_prediction else "DOWN"
                
                # Compare to prediction
                if actual_result == entry['prediction']:
                    entry['status'] = 'Correct'
                else:
                    entry['status'] = 'Incorrect'
    # --- END OF MOVED SECTION 3 ---


    # --- 4. (MOVED HERE) Update graph with new data ---
    # The graph will now show the newly resolved entries
    price_graph_fig = create_price_graph(df, new_history_log) # Use the new df and history


    # Limit history to 50 entries (increased from 20)
    if len(new_history_log) > 50:
        new_history_log = new_history_log[-50:]
    
    # Update the HTML table
    history_table_html = generate_history_table(new_history_log)
    
    # --- 6. Create HTML for the *last* new forecast display ---
    # (The 'new_forecast' variable will hold the last one from the loop)
    if new_forecast == 'UP':
        forecast_result_html = [
            html.Div('▲', style=STYLES['result_arrow_up']),
            html.Div('UP', style={**STYLES['result_text'], 'color': '#2ECC71'})
        ]
    else: # DOWN
        forecast_result_html = [
            html.Div('▼', style=STYLES['result_arrow_down']),
            html.Div('DOWN', style={**STYLES['result_text'], 'color': '#E74C3C'})
        ]
        
    
    # --- 7. Return all updated values ---
    return (
        price_graph_fig,
        forecast_result_html,
        history_table_html,
        df.to_json(date_format='iso'),
        new_history_log
    )


# --- Run the App ---
if __name__ == '__main__':
    app.run(debug=True, use_reloader=False, port=8051)