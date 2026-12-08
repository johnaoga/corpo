% v3 Run P (native Sort): the per-user combined model of op_rec_cp/cp_model.py in MiniZinc, solved by Gecode.
% use_sort = true : (Opt) through the Sort global (Gecode `sorted`, bounds consistent, Mehlhorn & Thiel 2000):
%                   theta = N-th largest score = srt[C-N+1] of the ascending sorted scores.
% use_sort = false: the decomposition used with CP-SAT (free threshold theta).
% Score_p = cst[p] + sum_k A[p,k] Rate[k]; x_p -> Score_p >= theta; not x_p -> Score_p <= theta; sum x = N;
% (Cat) upper / lower bounds, (Div) conflict pairs, (Expl)+(W-link)+(W-Rate): y_s -> Rate[sv[s]] >= st[s].
include "globals.mzn";

int: C; int: N; int: S;
array[1..S] of int: lo;
array[1..S] of int: hi;
array[1..C] of int: cst;
array[1..C, 1..S] of int: A;
array[1..C] of int: slo;
array[1..C] of int: shi;
array[1..C] of int: obj;
int: NC; array[1..NC] of int: ca; array[1..NC] of int: cb;
int: NG; array[1..NG] of set of int: grp; int: cat_up; array[1..NG] of int: cat_lo;
int: NS; array[1..NS] of int: sp; array[1..NS] of int: sv; array[1..NS] of int: st;
int: kappa;
array[1..C] of bool: expl_ok;
bool: use_opt;
bool: use_sort;
bool: use_expl;
array[1..C] of int: order;                 % candidates by decreasing fixed score (search order)

array[1..S] of var int: rate;
constraint forall(k in 1..S)(rate[k] >= lo[k] /\ rate[k] <= hi[k]);
array[1..C] of var int: score;
constraint forall(p in 1..C)(score[p] >= slo[p] /\ score[p] <= shi[p]);
constraint forall(p in 1..C)(score[p] = cst[p] + sum(k in 1..S where A[p, k] != 0)(A[p, k] * rate[k]));
array[1..C] of var bool: x;
constraint sum(p in 1..C)(bool2int(x[p])) = N;

var min(slo)..max(shi): theta;
array[1..C] of var min(slo)..max(shi): srt;
constraint if use_opt /\ use_sort then sort(score, srt) /\ theta = srt[C - N + 1] else true endif;
constraint if use_opt then forall(p in 1..C)((x[p] -> score[p] >= theta) /\ (not x[p] -> score[p] <= theta)) else true endif;

constraint forall(c in 1..NC)(not x[ca[c]] \/ not x[cb[c]]);
constraint forall(g in 1..NG)(sum(p in grp[g])(bool2int(x[p])) <= cat_up /\ sum(p in grp[g])(bool2int(x[p])) >= cat_lo[g]);

array[1..NS] of var bool: y;
constraint use_expl -> forall(s in 1..NS where sv[s] > 0)(y[s] -> rate[sv[s]] >= st[s]);
constraint use_expl -> forall(p in 1..C)(if expl_ok[p] then sum(s in 1..NS where sp[s] = p)(bool2int(y[s])) >= kappa * bool2int(x[p]) else not x[p] endif);

solve :: seq_search([bool_search([x[order[i]] | i in 1..C], input_order, indomain_max),
                     int_search(rate, input_order, indomain_min)])
      maximize sum(p in 1..C)(obj[p] * bool2int(x[p]));

output ["x=\(x)\n"];
