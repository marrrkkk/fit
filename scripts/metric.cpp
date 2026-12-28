// Non-overlapping 8x8 blocks, population moments, uniform RGB channel weights.
// Evaluate only, never linked to inference.
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" void measure(const uint8_t *a, const uint8_t *b, int w, int h, double *out) {
    double total=0, se=0;
    for (int y=0; y<h; y+=8) for(int x=0; x<w; x+=8) {
        for(int c=0;c<3;c++){
            int s=0,t=0,ss=0,tt=0,st=0;
            int n=std::min(8,h-y)*std::min(8,w-x);
            for(int i=y;i<std::min(y+8,h);i++) {
                int k=3*(i*w+x)+c;
                for(int j=x;j<std::min(x+8,w);j++,k+=3) {
                    int p=a[k], q=b[k];
                    s+=p; t+=q; ss+=p*p; tt+=q*q; st+=p*q;
                }
            }
            double u=double(s)/n,v=double(t)/n;
            double lum=(2*u*v+6.5025)/(u*u+v*v+6.5025);
            double structure=(2*(double(st)/n-u*v)+58.5225)/
                ((ss+tt)/double(n)-u*u-v*v+58.5225);
            total+=n*lum*structure;
            se+=ss+tt-2*st;
        }
    }
    out[0]=total/(3.*w*h);
    out[1]=10*std::log10(65025.*3*w*h/std::max(se,1.));
}
