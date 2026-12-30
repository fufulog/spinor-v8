#ifndef SPINOR_LOOP_PROGRAM_H
#define SPINOR_LOOP_PROGRAM_H
#include <stddef.h>
#include <stdint.h>

// One shared step. Three rails remember whether a candidate has matched
// literally, with <=1 substitution, and after replacing names by roles.
// The fourth rail latches a transported value from the first matching role.
enum { L_BITS=32,L_RAILS=4,L_IN=8,L_BOUND=32,L_ROWS=16,L_WAYS=6,
       L_H=12,L_BUCKETS=8192,L_RING=32768,L_WORD=64 };
typedef struct {
    int8_t query[L_BITS][L_BITS+1],key[L_BITS][L_BITS+1];
    // Pairs of ReLU units restore every rail to {0,1}.
    int8_t up[2*L_RAILS][L_IN+1],down[L_RAILS][2*L_RAILS];
} LWeights;
typedef struct {
    uint32_t literal,role;
} LKey;
typedef struct {
    uint8_t state[L_RAILS];
} LState;
typedef struct {
    // table indexed by four rails and four binary inputs
    LWeights w;
    LState cell[256];
} LProgram;
typedef struct {
    uint8_t y[L_ROWS],depth[L_ROWS],n;
} LHead;
typedef struct {
    LHead h[L_H];
    uint8_t part,mode,last,shape,second,third,kind,layout;
} LQuery;

typedef struct {
    uint32_t raw,shape,token,word,nchars,prefix;
    uint32_t chain[L_WAYS-1];
    uint8_t value;
} LRow;
typedef struct {
    LKey k;
    uint32_t start,len,link;
    uint8_t terminator;
} LToken;
typedef struct {
    uint32_t pos,ntok,nwords,prefix,len,begin,lastline,indent;
    uint32_t heads[L_WAYS][L_BUCKETS];
    uint32_t words[L_RING];
    uint8_t bytes[L_RING],classes[L_RING];
    LToken tok[L_RING];
    LRow history[L_RING];
} LMemory;
void loop_compile(LProgram *p);
void loop_dense(const LProgram *p,float out[L_RAILS],const float state[L_RAILS],
                LKey q,LKey k,unsigned points,unsigned valid);
void loop_reset(LMemory *m);
void loop_feed(LMemory *m,uint8_t y,int trusted);
void loop_prime(LMemory *m,const uint8_t *data,size_t n);
void loop_query(const LProgram *p,const LMemory *m,unsigned steps,LQuery *q);
#endif
