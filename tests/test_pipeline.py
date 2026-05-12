import pandas as pd

def test_dataset_loads():
    df = pd.read_csv("data/twitter_bot_sample.csv")
    assert not df.empty

def test_required_columns():
    df = pd.read_csv("data/twitter_bot_sample.csv")

    required_columns = [
        "Follower Count",
        "Following Count",
        "Retweet Count",
        "Mention Count",
        "Verified",
        "Account Age",
        "Bot"
    ]

    for col in required_columns:
        assert col in df.columns