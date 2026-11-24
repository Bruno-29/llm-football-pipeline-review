"""Player ratings per 90 minutes: successful actions ending in the final third."""
import pandas as pd

MIN_MINUTES = 270


def load_data(actions_path="actions.parquet", apps_path="appearances.parquet"):
    return pd.read_parquet(actions_path), pd.read_parquet(apps_path)


def player_minutes(apps):
    apps = apps.copy()
    apps["minutes"] = apps["minute_off"] - apps["minute_on"]
    return apps.groupby("player_id")["minutes"].sum()


def final_third_entries(actions):
    ok = (actions["result_name"] == "success") & (actions["start_x"] < 70.0) & (actions["end_x"] >= 70.0)
    return actions[ok].groupby("player_id").size()


def ratings(actions, apps):
    minutes = player_minutes(apps)
    entries = final_third_entries(actions).reindex(minutes.index, fill_value=0)
    table = pd.DataFrame({"minutes": minutes, "entries": entries})
    table["entries_per90"] = 90.0 * table["entries"] / table["minutes"]
    return table[table["minutes"] >= MIN_MINUTES].sort_values("entries_per90", ascending=False)


def main():
    actions, apps = load_data()
    table = ratings(actions, apps)
    print(f"{len(apps)} player appearances, {table.shape[0]} players with >= {MIN_MINUTES} minutes")
    print("top 10 by final-third entries per 90:")
    print(table.head(10).round(2).to_string())
    print("median minutes of qualified players:", float(table["minutes"].median()))
    table.to_csv("ratings.csv")


if __name__ == "__main__":
    main()
