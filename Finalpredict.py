import numpy as np
import pandas as pd
import time
import yfinance as yf
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
import Load_workbook 
import joblib

#to get from prices to % changes
def prices_to_returns(prices):
    if prices is None or len(prices) != 11:
        return None
    changes = []
    for i in range(10): #run though prices comparing 1st with 2nd then 2nd with 3rd and so on
        p1 = prices[i]
        p2 = prices[i+1]
        if p1 is None or p2 is None or p1 == 0: # if one of the 2 prices bieng checked is 0 then return none
            return None
        changes.append(((p2 / p1) - 1.0) * 100.0) # find change and convert to % format
    return changes

#gets the prices and turns data into dataframe
def load_prices_from_dataset(raw):
    df = pd.DataFrame(raw) #convert to dataframe

    #take only price columns
    price_df = df.iloc[:, 1:12].apply(pd.to_numeric , errors = "coerce")

    return price_df.to_numpy(dtype=float)

#main nn
class TinyNet(nn.Module):
    def __init__(self, in_dim=9, h1=32, h2=16, p=0.3): #9 inputs then 32 and 16 neurons on hiden layers
        super().__init__() 
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1), nn.ReLU(), nn.Dropout(p),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, 1)
        )
    def forward(self, x):
        return self.net(x)
    
#function to train the nn
def train_tinynet(X, y, X_val, y_val):
    epochs = 300 
    lr=1e-3
    weight_decay=1e-3
    batch_size=64
    stoptime=20
    showdata=True
    if torch.cuda.is_available() == True: #use gpu if avalible if not then cpu
        device = "cuda"
    else:
        device = "cpu"

    model = TinyNet(in_dim=X.shape[1]).to(device) #create nn with 9 inputs
    optimiser = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay) #adam optimiser to get better results
    loss_fn = nn.MSELoss() #see mean squared loss to see how well its doing

    #change numpy data to fit nn model
    Xtrain = torch.from_numpy(X).to(device)
    ytrain = torch.from_numpy(y).view(-1, 1).to(device)
    Xvalidate = torch.from_numpy(X_val).to(device)
    yvalidate = torch.from_numpy(y_val).view(-1, 1).to(device)

    best = float("inf"); wait = 0; best_state = None #track best predictor

    #create batches to loop over
    def batches(n, bs):
        for i in range(0, n, bs):
            yield slice(i, i+bs)

    #main loop
    for ep in range(1, epochs + 1): #from 1 to 300 epochs
        model.train() #training mode
        idx = torch.randperm(Xtrain.size(0), device=device) #shuffle training data so it doesnt just learn this dataset
        Xshuffled, yshuffled = Xtrain[idx], ytrain[idx] #shuffled training data
        for x in batches(Xshuffled.size(0), batch_size): #traing mixed batch one at a time
            xb = Xshuffled[x] #inputs
            yb = yshuffled[x] #target
            optimiser.zero_grad()#reset gradiant after each batch
            predict = model(xb)#feed input
            loss = loss_fn(predict, yb)#compare predction to target using mse
            loss.backward() #calculate gradiant for model to learn
            optimiser.step()#update nn weights with calculated gradiant

        model.eval() #evaluation mode check how models performing
        with torch.no_grad():
            vloss = loss_fn(model(Xvalidate), yvalidate).item() #get validation loss

        if showdata == True and ep % 25 == 0: #print data every 25 epochs
            print(f"TinyNet Epoch {ep:4d}  val MSE={vloss:.4f}") #show epoch and mse to 4dp

        #checking if we already have good loss for early stop
        if vloss < best : #if current loss is better than best loss 
            best, wait = vloss, 0 #update best and reset wait
            #create a dictionary to store the best version of the model's weights
            best_state = {}
            #loop through every parameter in the model
            for name, tensor in model.state_dict().items():
                #remove gradients amd move to CPU to save GPU memory and clone to freeze a copy
                clean_tensor = tensor.detach().cpu().clone()
                #Store the cleaned weight in the dictionary
                best_state[name] = clean_tensor

        else: #if loss isnt better than best
            wait += 1 
            if wait >= stoptime: #if its been too long since improvement 
                if showdata == True: #
                    print(f"Early stopping at epoch {ep} (best val MSE={best:.4f})") #early stop show epoch and mse
                break

    if best_state is not None:
        model.load_state_dict(best_state) #lowest loss gets chosen as final
    return model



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

#turn prices into inputs
def compute_input_from_prices(prices_11):
    rets = prices_to_returns(prices_11) # turn prices to returns
    if rets is None or len(rets) < 9: #if not enough data return none
        return None
    return np.array(rets[:9], dtype=np.float32).reshape(1, -1) #shape so first 9 are inputs


if __name__ == "__main__":
    print("Loading dataset from Load_workbook")
    raw = Load_workbook.getdataset()

    #Convert raw data into price matrix
    prices_mat = load_prices_from_dataset(raw)

    #Build returns matrix (N x 10) from 11 yearly prices
    returns = []
    for x in prices_mat:
        rets = prices_to_returns(list(map(float, x)))#turn 11 prices to 10 returns
        returns.append(rets) 

    # Filter out rows where we couldn't compute valid returns
    filtered = []
    for row in returns:
        if row is not None:
            filtered.append(row)

    if len(filtered) < 100:
        print("Less than 100 usable data. Ending")
        exit()

    returns_f = np.array(filtered, dtype=np.float32)#convert to numpy array


    X_raw = returns_f[:, :9]#9 inputs
    y_raw = returns_f[:, 9]#last targer

    x_scaler = StandardScaler().fit(X_raw) # standardise input and target for more consistent data teaching
    y_scaler = StandardScaler().fit(y_raw.reshape(-1, 1))
    X = x_scaler.transform(X_raw).astype(np.float32)
    y = y_scaler.transform(y_raw.reshape(-1, 1)).astype(np.float32).ravel()

    # 80 20 training validating split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Dataset ready...... samples={len(X)} ")

    #Train TinyNet
    print("Training TinyNet NN ")
    model = train_tinynet(X_train, y_train, X_val, y_val) # train model

    #evaluation mode
    model.eval()
    with torch.no_grad(): # no gradiant
        y_scaled_py = model(torch.from_numpy(X_val)).cpu().numpy().ravel()#pytorch format

    #turn output back into viewable % answers
    y_pred = y_scaler.inverse_transform(y_scaled_py.reshape(-1, 1)).ravel()
    y_true = y_scaler.inverse_transform(y_val.reshape(-1, 1)).ravel()


    print("\n % returns):") #print results
    print(f"  MSE={mean_squared_error(y_true, y_pred):.5f}")
    print(f"  MAE={mean_absolute_error(y_true, y_pred):.5f}")
    print(f"  R Squared ={r2_score(y_true, y_pred):.5f}")

    #Save model + scalers
    torch.save(model.state_dict(), "tinynet_model.pt")
    joblib.dump(x_scaler, "x_scaler.pkl")
    joblib.dump(y_scaler, "y_scaler.pkl")
    print("Saved model and scalers")

    #testing before website 
    while True:
        raw_ticker = input("\nEnter a stock ticker to predict next year's return ").strip()
        if not raw_ticker:
            break

        ticker = raw_ticker.upper()

        prices_11 = get_yearly_open_prices_yf(ticker)
        print(f"{ticker} 11 yearly 'Open' prices (Jan window): {prices_11}")


        X_in = compute_input_from_prices(prices_11)
        if X_in is None:
            print("missing or bad data")
            continue

        X_in_scaled = x_scaler.transform(X_in)
        with torch.no_grad():
            ypred_scaled = model(torch.from_numpy(X_in_scaled)).cpu().numpy().ravel()[0]
        ypred = float(y_scaler.inverse_transform([[ypred_scaled]]).ravel()[0])

        print(f" Predicted return for {ticker}: {ypred:.3f}%")
