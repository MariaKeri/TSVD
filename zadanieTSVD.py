from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import pandas as pd

spark = SparkSession.builder \
    .appName("Integrácia dát - poruchy") \
    .config("spark.driver.memory", "8g") \
    .getOrCreate()

# 1.1 Načítanie
print("Načítavam priebehy...")
priebehy_pd = pd.read_parquet("priebehy.parquet", engine="fastparquet")
priebehy_pd["t_utc"] = priebehy_pd["t_utc"].dt.tz_localize(None)
priebehy_pd["t_utc"] = priebehy_pd["t_utc"].astype("datetime64[us]")
priebehy_pd = priebehy_pd.drop(columns=["elektromer"])
print(f"Priebehy: {len(priebehy_pd)} riadkov")

# 1.2 Poruchy
print("Načítavam poruchy...")
poruchy_pd = pd.read_excel("Poruchy.xlsx", sheet_name="Evidencia poruch")
poruchy_pd["EIC kód"] = poruchy_pd["EIC kód"].ffill()
poruchy_pd["Dátum vzniku poruchy"] = poruchy_pd["Dátum vzniku poruchy"].ffill()
poruchy_pd["Ukončenie poruchy"] = poruchy_pd["Ukončenie poruchy"].ffill()
poruchy_pd = poruchy_pd.rename(columns={
    "EIC kód": "eic",
    "Dátum vzniku poruchy": "datum_vzniku",
    "Ukončenie poruchy": "datum_ukoncenia",
    "Typ poruchy": "typ_poruchy"
})
print(f"Poruchy: {len(poruchy_pd)} záznamov")

# 1.3 Integrácia cez pandas (nie Spark JOIN)
typy_poruch = [1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14, 15]

for typ in typy_poruch:
    priebehy_pd[f"porucha_{typ}"] = 0

print("Priraďujem poruchy k meraniam...")
for i, porucha in poruchy_pd.iterrows():
    mask = (
        (priebehy_pd["eic"] == porucha["eic"]) &
        (priebehy_pd["t_utc"] >= porucha["datum_vzniku"]) &
        (priebehy_pd["t_utc"] <= porucha["datum_ukoncenia"])
    )
    typ = int(porucha["typ_poruchy"])
    priebehy_pd.loc[mask, f"porucha_{typ}"] = 1
    if (i + 1) % 20 == 0:
        print(f"  Spracovaných {i + 1}/147 porúch...")

porucha_cols = [f"porucha_{typ}" for typ in typy_poruch]
priebehy_pd["has_porucha"] = (priebehy_pd[porucha_cols].sum(axis=1) > 0).astype(int)

print(f"\nIntegrácia hotová: {len(priebehy_pd)} riadkov")
print(f"S poruchou: {priebehy_pd['has_porucha'].sum()}")
print(f"Bez poruchy: {(priebehy_pd['has_porucha'] == 0).sum()}")

# 1.4 Uloženie a načítanie do Sparku
print("Ukladám a načítavam do Sparku...")
priebehy_pd.to_parquet("integrovane.parquet", engine="pyarrow")
del priebehy_pd
import gc
gc.collect()

integrovane_final = spark.read.parquet("integrovane.parquet")
print(f"Finálny počet riadkov: {integrovane_final.count()}")
integrovane_final.printSchema()
integrovane_final.show(10, truncate=False)

# 1.5 Kontrola rozloženia
print("=== Rozloženie has_porucha ===")
integrovane_final.groupBy("has_porucha").count().show()

# 1.6 Stratifikovaný sampling 10%
fractions = integrovane_final.select("has_porucha") \
    .distinct().rdd.map(lambda row: (row[0], 0.1)).collectAsMap()

vzorka = integrovane_final.stat.sampleBy("has_porucha", fractions, seed=42)

print(f"Pôvodný dataset:  {integrovane_final.count()} riadkov")
print(f"Vzorka (10%):     {vzorka.count()} riadkov")

print("\nRozloženie v pôvodnom datasete:")
integrovane_final.groupBy("has_porucha").count() \
    .withColumn("podiel", F.col("count") / integrovane_final.count()).show()

print("Rozloženie vo vzorke:")
vzorka.groupBy("has_porucha").count() \
    .withColumn("podiel", F.col("count") / vzorka.count()).show()