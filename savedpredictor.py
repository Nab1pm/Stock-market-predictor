import time
import numpy as np
import joblib
import torch
import yfinance as yf

from Finalpredict import TinyNet, compute_input_from_prices

#load file
MODEL_PATH = "tinynet_model.pt"
X_SCALER_PATH = "x_scaler.pkl"
Y_SCALER_PATH = "y_scaler.pkl"

if torch.cuda.is_available() == True: #use gpu if avalible if not then cpu
    device = "cuda"
else:
    device = "cpu"

#load scalers
x_scaler = joblib.load(X_SCALER_PATH) #input scaler
y_scaler = joblib.load(Y_SCALER_PATH) #returns scaler

#make the same model to predict
model = TinyNet(in_dim=9) #9 price change inputs
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

#function to get data to put into predictor
def get_yearly_open_prices_yf(ticker):
    ticker = ticker.upper() #double checking that the ticker is in all caps

    start = 2015 #get price data begining from 2015
    years = 11 #get 10 years of data from 2015 to 2025
    tk = yf.Ticker(ticker)
    prices = []

    for y in range(start, start + years): # loop from 2015 to 20205
        hist = tk.history(start=f"{y}-01-01", end=f"{y}-01-15") # 2 weeks of history just to make sure we get some sort of data
        if hist.empty:
            prices.append(None)
        else:
            prices.append(float(hist["Open"].iloc[0])) # add stock open price to array
        time.sleep(0.2) # to make sure yahoo doesnt block for requesting too much info too fast

    return prices

#prediction function using precious prices
def predict_next_year_return(ticker: str) -> float:
    ticker = ticker.upper() #double checking that the ticker is in all caps
    prices = get_yearly_open_prices_yf(ticker) #get prices for ticker 

    X_in = compute_input_from_prices(prices)#covernt prices to inputs
    if X_in is None:
        raise ValueError("Not enough/bad data")

    X_scaled = x_scaler.transform(X_in).astype(np.float32) #scale into to same style as the training data
    with torch.no_grad(): #no gradiant as its not needed and faster without
        inp = torch.from_numpy(X_scaled).to(device)
        ypredict_scaled = model(inp).cpu().numpy().ravel()[0]

    #convert answer into % gain to show user
    ypredict = float(y_scaler.inverse_transform([[ypredict_scaled]]).ravel()[0])
    return ypredict
