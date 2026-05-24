import pandas as pd
df = pd.read_csv('Queue_new.csv')
print(f'Total rows: {len(df)}')
print(f'Open: {len(df[df["status"]=="Open"])}')
print(f'Closed: {len(df[df["status"]=="Closed"])}')
print(f'Percentage Open: {len(df[df["status"]=="Open"])/len(df)*100:.1f}%')
