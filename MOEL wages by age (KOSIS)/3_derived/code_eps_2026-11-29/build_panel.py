import csv,io,os,sys,pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # run from any folder; outputs are written next to this script
D="../../1_raw/"   # raw KOSIS downloads (tables PAYN32 and PAYN42)
files={"PAYN32":D+"산업_학력_연령계층_성별_임금_및_근로조건_20261129110541.csv","PAYN42":D+"산업_학력_연령계층_성별_임금_및_근로조건_20261129110452.csv"}
out=[]
for tbl,f in files.items():
    b=open(f,'rb').read()
    try:t=b.decode('utf-8-sig')
    except:t=b.decode('cp949')
    R=list(csv.reader(io.StringIO(t)));yrs=R[0];items=R[1]
    for r in R[2:]:
        for j in range(4,len(r)):
            v=r[j]; 
            out.append(dict(table=tbl,industry=r[0],edu=r[1],sex=r[2],age=r[3],year=int(yrs[j]),item=items[j].split(' (')[0],value=None if v=='-' else float(v)))
df=pd.DataFrame(out)
w=df.pivot_table(index=['table','industry','year','edu','sex','age'],columns='item',values='value').reset_index()
w=w.rename(columns={'총근로시간':'hours_month','월임금총액':'wage_month_krw1000','근로자수':'workers'})
w.columns.name=None
w.to_csv('kosis_PAYN32_PAYN42_mfg_wages_edu_sex_age_2009_2025_long.csv',index=False,encoding='utf-8-sig')
print(w.shape); print(w.head()); print(w.groupby('table').year.agg(['min','max']))
