import pandas as pd

df = pd.read_csv(os.path.join(db, "openipf-2026-06-13-6112114a.csv"))

def table_clean(df):

    '''
    Sort out the csv.
    1. Drop unnecessary columns
    2. For international lifters, take meet data from EPF and IPF
    '''
    df.drop_duplicates(inplace=True, keep="first")
    df.drop(columns=["Squat4Kg", "Bench4Kg","Deadlift4Kg", "State", 
                     "Date", "MeetState", "MeetTown", "Sanctioned"])
    df = df[(df["Federation"] == "IrishPF") | 
            (((df["Federation"] == "EPF") | [df["Federation"] == "IPF"]) & df["Country"] == "Ireland")]
