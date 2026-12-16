#---------------------------------------------------------------------------------------------------------------------------
#Group 1: Libaries
#import libraries
import pandas as pd
import os
import glob
from dataretrieval import waterdata
from datetime import timedelta, date
import openmeteo_requests
from xgboost import XGBRegressor

#folder (inside the repo) where the daily predictions are saved
PREDICTIONS_DIR = 'predictions'
#---------------------------------------------------------------------------------------------------------------------------



#---------------------------------------------------------------------------------------------------------------------------
#Group 2: Downloading WaterHeight
#create a cashe to save data (if it exists it doesnt do anything)
#on GitHub this folder is kept between runs by the workflow, so old years are only downloaded once
os.makedirs('cache', exist_ok=True)

#set start date (earliest value for data set)
window_start = date(2007, 10, 1)

#set end date (today)
end = (date.today())

#create list to store values
frames = []

#loop that ends when all data requested
while window_start < end:
    #set window_end to start of next year
    window_end = min(date(window_start.year + 1,1,1), end)

    #create a cashe to save data for each year
    file = f'cache/{window_start.year}.csv'

    #checks if cashe already exists, if so gets it
    if os.path.exists(file):
        frame = pd.read_csv(file, parse_dates=['time'], low_memory = False)
    else:
        #downloads data not downloaded yet
        print(f'Downloading USGS data for {window_start.year}...')
        frame, _ = waterdata.get_continuous(
            monitoring_location_id='USGS-08156800',
            parameter_code='00065',
            time=f'{window_start}T00:00:00/{window_end}T00:00:00',)

        #doesnt save last year so we always get fresh data from this year
        if window_start.year < end.year:
            frame.to_csv(file, index=False)

    #add data to list
    frames.append(frame)

    #move window_start to window_end for loop to request next years
    window_start = window_end

#create df from data
df = pd.concat(frames, ignore_index=True)

#format time and sort csv by time
df['time'] = pd.to_datetime(df['time'], utc=True).dt.tz_convert('America/Chicago')
df = df.sort_values('time')

#rename columns
df = df.rename(columns={'time': 'DATE', 'value': 'WaterHeight'})

#drop useless columns
df = df.drop_duplicates(subset='DATE')
df = df.set_index('DATE')
df = df[['WaterHeight']]
df['WaterHeight'] = pd.to_numeric(df['WaterHeight'], errors='coerce')

#add missing 5 min rows and interpolate value but leave out gaps that are longer than an hour
df = df.resample('5min').interpolate(method='linear', limit=120000, limit_area='inside')
df = df.reset_index()

#save df
df1 = df
#---------------------------------------------------------------------------------------------------------------------------



#---------------------------------------------------------------------------------------------------------------------------
#Group 3: Download Open-Meteo previous Data
openmeteo = openmeteo_requests.Client()

#set params
params = {
    'latitude': 30.26715,
    'longitude': -97.74306,
    'start_date': '2007-09-30',
    'end_date': str(date.today()),
    'hourly': ['temperature_2m',
               'relative_humidity_2m',
               'dew_point_2m',
               'wind_direction_10m',
               'wind_speed_10m',
               'precipitation'],
    'timezone': 'America/Chicago',
    'temperature_unit': 'fahrenheit',
    'wind_speed_unit': 'kn',
    'precipitation_unit': 'inch',
    }
response = openmeteo.weather_api('https://archive-api.open-meteo.com/v1/archive', params=params)[0]

#get data
hourly = response.Hourly()
hourly_data = {'date': pd.date_range(start = pd.to_datetime(hourly.Time(),unit = 's', utc = True),
                                     end =  pd.to_datetime(hourly.TimeEnd(), unit = 's', utc = True),
                                     freq = pd.Timedelta(seconds = hourly.Interval()), inclusive = 'left')
                                     .tz_convert('America/Chicago')}

#make columns (same order as the 'hourly' list above)
variables = ['temperature_2m',
             'relative_humidity_2m',
             'dew_point_2m',
             'wind_direction_10m',
             'wind_speed_10m',
             'precipitation']
for i, name in enumerate(variables):
    hourly_data[name] = hourly.Variables(i).ValuesAsNumpy()

#make it a csv
df = pd.DataFrame(hourly_data)
df['date'] = pd.to_datetime(df['date'])
df = df.rename(
    columns={
    'temperature_2m':'Temperature(F)',
    'dew_point_2m':'DewPoint(F)',
    'relative_humidity_2m':'RelativeHumidity(F)',
    'wind_direction_10m':'WindDirection',
    'wind_speed_10m':'WindSpeed(K)',
    'precipitation':'Precipitation(In)'})

#add rows for each 5 minitues
df = df.set_index('date')
timestamps = pd.date_range(start='2007-10-01', end=date.today(), freq='5min', tz='America/Chicago')
combined_index = df.index.union(timestamps).sort_values()
df = df.reindex(combined_index)

#interpolate missing values
df = df.interpolate(method='time')

#remove all rows not fitting the 5 min and return column name to normal
df = df.loc[timestamps].reset_index().rename(columns={'index': 'date'})

#save df
df2 = df
#---------------------------------------------------------------------------------------------------------------------------



#---------------------------------------------------------------------------------------------------------------------------
#Group 4: Download Open-Meteo future data
openmeteo = openmeteo_requests.Client()

#set params
params = {
    'latitude': 30.2672,
    'longitude': -97.7431,
    'hourly': ['temperature_2m',
               'dew_point_2m',
               'relative_humidity_2m',
               'wind_direction_10m',
               'wind_speed_10m',
               'precipitation'],
    'timezone': 'America/Chicago',
    'past_days': 0,
    'wind_speed_unit': 'kn',
    'temperature_unit': 'fahrenheit',
    'precipitation_unit': 'inch',
    }
response = openmeteo.weather_api('https://api.open-meteo.com/v1/forecast', params=params)[0]

#get data
hourly = response.Hourly()
hourly_data = {'date': pd.date_range(start = pd.to_datetime(hourly.Time(),unit = 's', utc = True),
                                     end =  pd.to_datetime(hourly.TimeEnd(), unit = 's', utc = True),
                                     freq = pd.Timedelta(seconds = hourly.Interval()), inclusive = 'left')
                                     .tz_convert('America/Chicago')}

#make columns
variables = ['temperature_2m',
             'dew_point_2m',
             'relative_humidity_2m',
             'wind_direction_10m',
             'wind_speed_10m',
             'precipitation']
for i, name in enumerate(variables):
    hourly_data[name] = hourly.Variables(i).ValuesAsNumpy()

#make it a csv
df = pd.DataFrame(hourly_data)
df['date'] = pd.to_datetime(df['date'])
df = df.rename(columns={'temperature_2m':'Temperature(F)',
                        'dew_point_2m':'DewPoint(F)',
                        'relative_humidity_2m':'RelativeHumidity(F)',
                        'wind_direction_10m':'WindDirection',
                        'wind_speed_10m':'WindSpeed(K)',
                        'precipitation':'Precipitation(In)',
                        'date':'DATE'})

#add rows for each 5 minitues
df = df.set_index('DATE')
timestamps = pd.date_range(start=(date.today()),
                           end=(date.today()+timedelta(days=7)),
                           freq='5min',
                           tz='America/Chicago',
                           inclusive='left')
combined_index = df.index.union(timestamps).sort_values()
df = df.reindex(combined_index)

#interpolate missing values
df = df.interpolate(method='time')

#remove all rows not fitting the 5 min and return column name to normal
df = df.loc[timestamps].reset_index().rename(columns={'index': 'DATE'})

#save df
df4 = df
#---------------------------------------------------------------------------------------------------------------------------



#---------------------------------------------------------------------------------------------------------------------------
#Group 5: Merge csv's
df2 = df2.rename(columns={'date': 'DATE'})
df = df1.merge(df2, on='DATE', how='outer').sort_values('DATE')   # match rows by timestamp
df = df[df['DATE'] >= df1['DATE'].min()]
df3 = df
#add the forecast rows on the end
df = pd.concat([df3, df4], ignore_index=True).drop_duplicates(subset='DATE', keep='first')
df['DATE'] = df['DATE'].dt.tz_localize(None)
df = df.sort_values('DATE').reset_index(drop=True)
#---------------------------------------------------------------------------------------------------------------------------



#---------------------------------------------------------------------------------------------------------------------------
#Group 6: Create XGboost model to predict WaterHeight
#only predict rows after last value not missing data
last_obs = df.loc[df['WaterHeight'].notna(), 'DATE'].max()
pred_start = pd.Timestamp(date.today())
pred_end = pred_start + pd.Timedelta(days=7)
to_predict = df[(df['DATE'] > last_obs) & (df['DATE'] < pred_end)]

#sets variable for later (pretty much always 8 days)
max_h = int(-(-(pred_end - last_obs) // pd.Timedelta(days=1)))

#create prediction list
preds = {}
scores = []

#checks how well it can predict the next 7 days
for h in range(1, max_h + 1):
    #make water height values for XG boost (288 is how many rows per day)
    df['YesterdaysWaterHeight'] = df['WaterHeight'].shift(288*h)

    #training data is not missing values
    train = df[df['WaterHeight'].notna()]

    #testing data is the entire last year
    test = train[train['DATE'] >= last_obs - pd.Timedelta(days=365)]

    #drop last year so it doesnt train on the test
    train = train.drop(test.index)

    #tells xgboost what columns to train on
    features = [c for c in df.columns if c not in ['WaterHeight', 'DATE']]

    #actual model
    model = XGBRegressor(
        n_estimators=500,
        max_depth=3,
        learning_rate=0.05,
        tree_method='hist',
        eval_metric='rmse',
        n_jobs=-1)
    model.fit(train[features], train['WaterHeight'])

    train_r2 = model.score(train[features], train['WaterHeight'])
    test_r2 = model.score(test[features], test['WaterHeight'])
    scores.append((h, train_r2, test_r2))
    print(f'{h}d ahead  Train R^2--{train_r2:.4f}  Test R^2--{test_r2:.4f}')

    #day is equal to h (h=1 gets first 24 hours after last waterheight data, h=2 gets second 24 hours and so on)
    day = to_predict[(to_predict['DATE'] > last_obs + pd.Timedelta(days=h-1))
                     & (to_predict['DATE'] <= last_obs + pd.Timedelta(days=h))]

    #predict the day set before and save it to prediction list
    if len(day):
        preds.update(zip(day.index, model.predict(df.loc[day.index, features])))

#save prediction to df
df.loc[list(preds), 'WaterHeight'] = list(preds.values())
#---------------------------------------------------------------------------------------------------------------------------



#---------------------------------------------------------------------------------------------------------------------------
#Group 7: Save todays predictions to the repo and remove the old ones
os.makedirs(PREDICTIONS_DIR, exist_ok=True)

#remove old predictions
for old in glob.glob(os.path.join(PREDICTIONS_DIR, '*')):
    if os.path.basename(old) != '.gitkeep':
        os.remove(old)

#only keep the predicted rows (not the whole history)
out = df[(df['DATE'] >= pred_start) & (df['DATE'] < pred_end)][['DATE', 'WaterHeight']].copy()

#removes values that already exist today (makes it messy otherwise)
out['Source'] = 'observed'
out.loc[out.index.isin(list(preds)), 'Source'] = 'predicted'

#sorts by date
out = out.sort_values('DATE')

today = date.today().isoformat()
out.to_csv(os.path.join(PREDICTIONS_DIR, f'predictions_{today}.csv'), index=False)

#save how good the models were so you can check them later
with open(os.path.join(PREDICTIONS_DIR, f'model_scores_{today}.txt'), 'w') as f:
    f.write(f'Run date: {today}\n')
    f.write(f'Last observed water height: {last_obs}\n')
    f.write(f'Predicted rows: {len(out)}\n\n')
    for h, tr, te in scores:
        f.write(f'{h}d ahead  Train R^2 {tr:.4f}  Test R^2 {te:.4f}\n')

print(f'Saved {len(out)} predicted rows to {PREDICTIONS_DIR}/predictions_{today}.csv')
#---------------------------------------------------------------------------------------------------------------------------
