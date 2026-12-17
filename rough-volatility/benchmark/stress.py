from valuation import *
def stress(pair):
    name,m=pair
    data=pd.read_csv('pricing.csv')
    rows=[]
    for _,r in data[(data.model==name)&(data.months==1)&(data.steps_month==8)].iterrows():
        x=r[['s','l','param3','param4']].to_numpy(float)
        paths=[]; neg=[]
        for j in range(4):
            f,e,u=simulate(name,x,m,innovations(m,13,220+j))
            paths.append(f); neg.append(u)
        a,b=measure(np.hstack(paths))
        for idx in test:
            rows.append([name,m,r.seed,months[idx],a[idx]-vol[idx],b[idx]-slope[idx],(bs(0,a)-bs(0,vol))[idx],np.mean(neg)])
    return rows
if __name__=='__main__':
    with Pool(3) as pool:
        rows=sum(pool.map(stress,[(name,m) for m in [4,8,16,32] for name in bounds]),[])
    d=pd.DataFrame(rows,columns='model grid seed month iv skew call neg'.split())
    d.to_csv('stress.csv',index=False)
    print(np.sqrt((d.set_index(['model','grid'])[['iv','skew','call']]**2).groupby(level=[0,1]).mean()))
