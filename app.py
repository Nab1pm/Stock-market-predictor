from flask import Flask, render_template, redirect, request, url_for, session, jsonify, flash
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash
from pathlib import Path
import random
from savedpredictor import predict_next_year_return
import yfinance as yf
import numpy as np

 #setup flash and database
app = Flask(__name__, instance_relative_config=True)
app.secret_key = "your_secret_key"
Path(app.instance_path).mkdir(parents=True, exist_ok=True)
db_file = Path(app.instance_path) / "users.db"
app.config['SQLALCHEMY_DATABASE_URI'] = f"sqlite:///{db_file.resolve()}"
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

#user table
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    first_name = db.Column(db.String(80), nullable=False, default="")
    last_name = db.Column(db.String(80), nullable=False, default="")
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(256), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False, default="")
    risk = db.Column(db.Integer, nullable=True)  
    

    def __repr__(self):
        return f"<User {self.username}>"
#watchlist table
class WatchlistItem(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False, index=True)
    ticker = db.Column(db.String(32), nullable=False)

    __table_args__ = (db.UniqueConstraint('user_id', 'ticker', name='uix_user_ticker'),) # stop duplication

    def to_dict(self):
        return {"id": self.id, "ticker": self.ticker}

#3 sets of stocks to choose from for reccomendation system
lowrisk = ["SPY","VOO","IVV","DIA","QQQ","GLD","IAU","SLV","NOBL","VIG","DGRO","HDV","SCHD","KO","PEP","PG","JNJ","CL","KMB","GIS","HSY","MCD","WMT","COST","TGT","VZ","T"]

medrisk = ["MSFT","AAPL","GOOGL","AMZN","META","NVDA","TSLA","AVGO","ADBE","NFLX","JPM","BAC","V","MA","AXP","UNH","LLY","MRK","ABBV","TMO","CAT","DE","GE","HON","LMT"]

highrisk = ["GME","AMC","PLTR","HOOD","COIN","MARA","RIOT","CLSK","CIFR","HUT","RIVN","LCID","NKLA","NIO","XPEV","BYND","PTON","SPCE","RKLB","ASTS","SOFI","UPST","AFRM","SQ","SHOP","BTC-USD"]


def get_recommended_tickers(risk):
    #based on risk level, picks certain amount of high/med/low volatility stocks/etfs/cryptos
    tickers = []

    if risk == 1:
        tickers += random.sample(lowrisk, 7)
        tickers += random.sample(medrisk, 3)

    elif risk == 2:
        tickers += random.sample(lowrisk, 5)
        tickers += random.sample(medrisk, 4)
        tickers += random.sample(highrisk, 1)

    elif risk == 3:
        tickers += random.sample(lowrisk, 3)
        tickers += random.sample(medrisk, 4)
        tickers += random.sample(highrisk, 3)

    elif risk == 4:
        tickers += random.sample(lowrisk, 2)
        tickers += random.sample(medrisk, 3)
        tickers += random.sample(highrisk, 5)

    elif risk == 5:
        tickers += random.sample(lowrisk, 1)
        tickers += random.sample(medrisk, 3)
        tickers += random.sample(highrisk, 6)

    return tickers

#set up user session
def get_user_from_session():
    user_id = session.get('user_id')
    if user_id:
        return User.query.get(user_id)
    return None

#helper for login
def login_required(func):
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login", next=request.path))
        return func(*args, **kwargs)
    wrapper.__name__ = func.__name__
    return wrapper


#home page
@app.route("/")
def home():
    user = get_user_from_session()
    return render_template("home.html", user=user)

#login
@app.route("/login", methods=["GET", "POST"])
def login():
    user = get_user_from_session()
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password): #check if passwords match and username
            session["user_id"] = user.id
            session["username"] = user.username
            next_url = request.args.get("next") or url_for("home")
            return redirect(next_url)
        else:
            flash("Invalid username or password", "error")
            return render_template("login.html", error="Invalid username or password", user=user)

    return render_template("login.html", user=user)

@app.route("/logout")
def logout():
    session.clear() #remove user in session
    return redirect(url_for("login"))

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        first_name = request.form.get("first_name", "").strip() 
        last_name = request.form.get("last_name", "").strip() 
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        email = request.form.get("email", "").strip()

        if not username or not password:
            flash("Username and password required.", "error")
            return render_template("register.html", error="Username and password required.")

        
        
        if User.query.filter_by(username=username).first():
            flash("Username already exists", "error")
            return render_template("register.html", error="Username already exists")
        if email and User.query.filter_by(email=email).first():
            flash("Email already used", "error")
            return render_template("register.html", error="Email already used")
        
        hashed_password = generate_password_hash(password, method='pbkdf2:sha256', salt_length=16) #store password as hash for user safety
        new_user = User(
            first_name=first_name,
            last_name=last_name,
            username=username,
            password=hashed_password,
            email=email or "" #optional
        )
        db.session.add(new_user)
        db.session.commit()

        flash("Registration successful! Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")

@app.route("/profile")
def profile():
    user = get_user_from_session()
    if user:
        return render_template("profile.html", user=user)
    return redirect("/login") #if no user session then login page

@app.route("/risk", methods=["GET", "POST"]) #risk assessment page
@login_required
def risk():
    user = get_user_from_session()
    if request.method == "POST":
        try:
            q1 = int(request.form.get("q1", 0))
            q2 = int(request.form.get("q2", 0))
            q3 = int(request.form.get("q3", 0))
            q4 = int(request.form.get("q4", 0))
            q5 = int(request.form.get("q5", 0))
 
            total = q1 + q2 + q3 + q4 + q5

            if total <= 8:
                risk = 1          
            elif total <= 12:
                risk = 2             
            elif total <= 17:
                risk = 3             
            elif total <= 21:
                risk = 4            
            else:
                risk = 5  
                
            user.risk = risk #change user risk level 
            db.session.commit()

            flash("Risk profile saved.")
            return redirect(url_for("profile"))
        except Exception as e:
            flash(str(e), "error")

    return render_template("risk.html", user=user)

#get stocks volatility
def get_volatility(ticker):
    years = 3
    try: #to stop crash on error
        x = yf.Ticker(ticker).history(period=f"{years}y") #3 year history
        if x.empty or "Close" not in x: #if no data then none
            return None

        returns = x["Close"].pct_change().dropna() #percent change close 
        if returns.empty:
            return None

        dailyvol = float(returns.std()) #standard deviation of returns 
        yearvol = dailyvol * np.sqrt(252)  #252 days since stocks are open 252 days
        
        return yearvol #return yearly volatility
    except Exception:
        return None

#convert volatility to risk
def volatility_to_risk(vol: float | None) -> int | None:

    if vol is None:
        return None
    if vol < 0.15:
        return 1
    elif vol < 0.25:
        return 2
    elif vol < 0.35:
        return 3
    elif vol < 0.50:
        return 4
    else:
        return 5


@app.route("/api/recommended", methods=["GET"])
@login_required
def recommended_get():
    user = get_user_from_session()
    if not user:
        return jsonify({"error": "Not logged in"}), 400

    if user.risk is None:
        return jsonify({"error": "Risk level not set"}), 400

    rec_tickers = get_recommended_tickers(user.risk) # gets reccomeneded tickers

    data = []

    for t in rec_tickers: #get info on recomended tickers
        price = None 
        change = None
        pct_change = None
        try:
            tk = yf.Ticker(t)
            hist = tk.history(period="2d")
            if not hist.empty:
                closes = hist["Close"].tolist()
                if len(closes) == 1:
                    price = float(closes[-1]) #price = last close
                else:
                    prev = float(closes[-2]) 
                    last = float(closes[-1])
                    price = last
                    if prev != 0:
                        change = last - prev #diffrence in price
                        pct_change = (change / prev) * 100.0 #turn diffrence into %
        except Exception:
            pass

        data.append({
            "ticker": t,
            "price": price,
            "change": change,
            "pct_change": pct_change
        })

    return jsonify({
        "risk": user.risk,
        "stocks": data
    })

#calculate risk of watchlist
@app.route("/api/watchlist-risk", methods=["GET"])
@login_required
def watchlist_risk_summary():
    user = get_user_from_session()
    if not user:
        return jsonify({"error": "No user"}), 400

    if user.risk is None:
        return jsonify({"error": "Risk not set"}), 400

    items = WatchlistItem.query.filter_by(user_id=user.id).all() #get all stocks in watchlist
    if not items:
        return jsonify({
            "userRiskScore": user.risk,
            "portfolioRiskScore": None,
            "message": "No tickers in watchlist.",
            "tickers": []
        })

    ticker_info = []
    risk_levels = []

    for item in items: # add all watchlist info in ticker_info
        vol = get_volatility(item.ticker)
        level = volatility_to_risk(vol)
        ticker_info.append({
            "ticker": item.ticker,
            "annualVol": vol,
            "riskLevel": level
        })
        if level is not None:
            risk_levels.append(level)

    if not risk_levels:
        return jsonify({
            "userRiskScore": user.risk,
            "portfolioRiskScore": None,
            "message": "Unable to compute risk levels for any tickers.",
            "tickers": ticker_info
        })

    portfolio_risk = round(sum(risk_levels) / len(risk_levels), 1) # get average of all risk in stocks assuming equal diversification

    diff = portfolio_risk - user.risk #find diffrence in user risk and watchlist risk
    if diff > 1:
        message = "Your watchlist appears more aggressive than your stated risk tolerance."
    elif diff > 0.5:
        message = "Your watchlist is slightly more aggressive than your stated risk tolarance."
    elif diff < -1:
        message = "Your watchlist appears more tame than your stated risk tolerance."
    elif diff < -0.5:
        message = "Your watchlist is slightly more tame than your stated risk tolerance."
    else:
        message = "Your watchlist risk is broadly aligned with your stated risk tolerance."

    return jsonify({
        "userRiskScore": user.risk,
        "portfolioRiskScore": portfolio_risk,
        "message": message,
        "tickers": ticker_info
    })

#watchlist info
@app.route("/api/watchlist", methods=["GET"])
@login_required
def watchlist_get():
    user_id = session["user_id"]
    items = WatchlistItem.query.filter_by(user_id=user_id).all() #get all watchlist tickers

    tickers = [i.ticker for i in items]
    dataticker = {}

    for t in tickers:
        try:
            tk = yf.Ticker(t)
            
            
            hist = tk.history(period="2d") #get recent history for data
            if not hist.empty:
                closes = hist["Close"].tolist()
                if len(closes) == 1:
                    last_price = float(closes[-1]) #most recent close
                    prev_close = None
                else:
                    prev_close = float(closes[-2])
                    last_price = float(closes[-1])

                if prev_close is not None and prev_close != 0:
                    change = last_price - prev_close # get change in today and yestreday close
                    pct_change = (change / prev_close) * 100.0 #change to % 
                else:
                    change = None
                    pct_change = None
            else:
                last_price = None
                change = None
                pct_change = None
        except Exception:
            last_price = None
            change = None
            pct_change = None

        dataticker[t] = {
            "price": last_price,
            "change": change,
            "pct_change": pct_change,
        }

    out = []
    for i in items:
        info = dataticker.get(i.ticker, {})
        out.append({
            "id": i.id,
            "ticker": i.ticker,
            "price": info.get("price"),
            "change": info.get("change"),
            "pct_change": info.get("pct_change"),
        })

    return jsonify(out)

#add watchlist item
@app.route("/api/watchlist", methods=["POST"])
@login_required
def watchlist_add():
    user_id = session["user_id"]
    data = request.get_json()
    ticker = (data.get("ticker")).strip().upper()

    if not ticker:
        return jsonify({"error": "No ticker"}), 400

    exists = WatchlistItem.query.filter_by(user_id=user_id, ticker=ticker).first() #check if already in
    if exists:
        return jsonify({"error": "Ticker already in watchlist"}), 400

    item = WatchlistItem(user_id=user_id, ticker=ticker) #create new data for table
    db.session.add(item) #add
    db.session.commit() #save
    return jsonify(item.to_dict()), 201


#delete watchlist ticker
@app.route("/api/watchlist/<int:item_id>", methods=["DELETE"])
@login_required
def watchlist_remove(item_id):
    user_id = session["user_id"]
    item = WatchlistItem.query.filter_by(id=item_id, user_id=user_id).first()
    if not item:
        return jsonify({"error": "Not found"}), 404

    db.session.delete(item)
    db.session.commit()
    return jsonify({"ok": True})

#predict
@app.route("/api/predict")
@login_required
def predict():
    ticker = request.args.get("ticker")
    if not ticker:
        return jsonify({"error": "No ticker"}), 400

    try:
        predicted_return = predict_next_year_return(ticker)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception:
        return jsonify({"error": "Prediction failed"}), 500

    return jsonify({
        "ticker": ticker.upper(),
        "predictedReturn": round(predicted_return, 2)
    })


if __name__ == "__main__":
    with app.app_context():
        
        
        db.create_all()
    app.run(debug=True)
