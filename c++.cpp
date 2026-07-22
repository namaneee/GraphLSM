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
int n,q; cin>>n>>q;
vector<int> a(n);
for(int i=0;i<n;i++) cin>>a[i];
vector<int>b=a;
sort(b.begin(),b.end());
if(a==b){
    cout<<0<<endl;
    return;
}
for(int k=1;k<=n;k=k*2){
    int t=k*2;
    bool y=true;
    for(int i=0;i<n;i=i+t){
        int h=min(n,i+t);
        vector<int> boom(a.begin()+i,a.begin()+h);
        sort(boom.begin(),boom.end());
        for(int j=0;j<boom.size();j++){
            if(boom[j]!=b[i+j]){
                y=false;
                break;
            }
        }
        if(y==false) break;
    }
    if(y==true){
        cout<<k<<endl;
        return;
    }
}

   



}
int main(){
ios_base::sync_with_stdio(0);cin.tie(0);
int t=1;cin>>t;
while(t--)solve();
return 0;
}