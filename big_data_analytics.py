from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, avg, sum as _sum, min as _min, max as _max, desc
from pyspark.sql.types import NumericType

def main(input_path: str, output_dir: str = "outputs"):
    spark = (
        SparkSession.builder
        .appName("CODTECH-BIG-DATA-ANALYSIS")
        .getOrCreate()
    )

    # ---- READ CSV/PARQUET ----
    if input_path.lower().endswith(".parquet"):
        df = spark.read.parquet(input_path)
    else:
        df = (spark.read
              .option("header", True)
              .option("inferSchema", True)
              .csv(input_path))

    print("\n=========== BASIC INFO ===========")
    rows = df.count()
    cols = len(df.columns)
    print("Total Rows:", rows)
    print("Total Columns:", cols)
    df.printSchema()

    # ---- SCALABILITY DEMO ----
    print("\n=========== SCALABILITY ===========")
    print("Initial partitions:", df.rdd.getNumPartitions())
    df2 = df.repartition(8)
    print("After repartition:", df2.rdd.getNumPartitions())

    # Cache (big data style)
    df2.cache()

    # ---- MISSING VALUES (top 10) ----
    print("\n=========== MISSING VALUES (Top 10) ===========")
    missing = []
    for c in df2.columns:
        miss = df2.filter(col(c).isNull()).count()
        missing.append((c, miss))
    missing.sort(key=lambda x: x[1], reverse=True)
    for c, miss in missing[:10]:
        rate = (miss / rows) if rows else 0
        print(f"{c:30s} missing={miss:8d}  rate={rate:.2%}")

    # ---- NUMERIC SUMMARY ----
    numeric_cols = [f.name for f in df2.schema.fields if isinstance(f.dataType, NumericType)]
    print("\n=========== NUMERIC SUMMARY (first 8 numeric cols) ===========")
    use_num = numeric_cols[:8]
    if use_num:
        exprs = []
        for c in use_num:
            exprs += [
                _min(col(c)).alias(f"{c}_min"),
                _max(col(c)).alias(f"{c}_max"),
                avg(col(c)).alias(f"{c}_avg"),
            ]
        df2.select(exprs).show(truncate=False)
    else:
        print("No numeric columns found.")

    # ---- TOP CATEGORIES (first string col) ----
    string_cols = [f.name for f in df2.schema.fields if f.dataType.simpleString() == "string"]
    if string_cols:
        c = string_cols[0]
        print(f"\n=========== TOP 10 VALUES for {c} ===========")
        df2.groupBy(c).agg(count("*").alias("rows")).orderBy(desc("rows")).show(10, truncate=False)

    spark.stop()
    print("\nDONE ✅")

if __name__ == "__main__":
   
    INPUT_PATH = r"C:\Users\parth\Downloads\Chocolate Sales (2).csv"
    main(INPUT_PATH)
