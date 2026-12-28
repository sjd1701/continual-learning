import copy
import pandas as pd
import mlflow
from river import reco, optim, metrics, utils

# ratings, oldest first
ratings = pd.read_csv("ml-100k/u.data", sep="\t", names=["user", "item", "rating", "time"])
ratings = ratings.sort_values("time")
movies = pd.read_csv("ml-100k/u.item", sep="|", encoding="latin-1", header=None, usecols=[0, 1])
titles = dict(zip(movies[0], movies[1]))

split = int(len(ratings) * 0.8)
old, new = ratings.iloc[:split], ratings.iloc[split:]

# train on old data
model = reco.BiasedMF(n_factors=10, bias_optimizer=optim.SGD(0.025), latent_optimizer=optim.SGD(0.05),
                      latent_initializer=optim.initializers.Normal(mu=0.0, sigma=0.1, seed=71), seed=42)
for r in old.itertuples():
    model.learn_one(str(r.user), str(r.item), r.rating)

static = copy.deepcopy(model)   # never learns again
static_mae = utils.Rolling(metrics.MAE(), window_size=2000)
online_mae = utils.Rolling(metrics.MAE(), window_size=2000)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("exp5b-continual-learning")

with mlflow.start_run(run_name="online"):
    for step, r in enumerate(new.itertuples(), start=1):
        u, i = str(r.user), str(r.item)
        static_mae.update(r.rating, static.predict_one(u, i))
        online_mae.update(r.rating, model.predict_one(u, i))
        model.learn_one(u, i, r.rating)   # keeps learning
        if step % 2000 == 0:
            mlflow.log_metric("static_mae", static_mae.get(), step=step)
            mlflow.log_metric("online_mae", online_mae.get(), step=step)

print("Static model error:", round(static_mae.get(), 4))
print("Online model error:", round(online_mae.get(), 4))

# top 5 unseen movies for user 196
seen = set(ratings[ratings.user == 196].item)
scores = {m: model.predict_one("196", str(m)) for m in titles if m not in seen}
for m in sorted(scores, key=scores.get, reverse=True)[:5]:
    print(titles[m], round(scores[m], 2))