#include<bits/stdc++.h>
using namespace std;
using ll=long long;
using vi=vector<int>;
using vll=vector<ll>;
using pii=pair<int,int>;
using pll=pair<ll,ll>;
#define pb push_back
#define mp make_pair
#define all(x) (x).begin(),(x).end()
#define sz(x) (int)(x).size()
#define F first
#define S second
#define endl '\n'
const int MOD=1e9+7;const int INF=1e9;const ll LLINF=1e18;
void solve(){
int n; cin>>n;
vector<int> a(n),b(n);
for(int i=0;i<n;i++) cin>>a[i];
for(int i=0;i<n;i++) cin>>b[i];
int m1=0,m0=0,mm1=0,mm0=0;
for(int i=0;i<n;i++){
    if(a[i]!=b[i]){
        if(a[i]==1) mm1++;
        else mm0++;
    }
    else{
        if(a[i]==1) m1++;
        else m0++;
    }
    
}
if(mm1==0&&mm0==0)cout<<0<<endl;
else if(mm1%2!=0) cout<<1<<endl;
else if(mm1%2==0&&mm1!=0){
     cout<<2<<endl;
}
else{
  if(m1>0&&m0>0) cout<<2<<endl;
  else cout<<-1<<endl;
}

   



}
int main(){
ios_base::sync_with_stdio(0);cin.tie(0);
int t=1;cin>>t;
while(t--)solve();
return 0;
}