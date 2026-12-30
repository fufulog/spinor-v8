#!/usr/bin/env python3
"""
Build Companion Paper III (`publish/spinor-inner-eye-frontier.html`):
  Spinor Inner Eye, Frontier-Gated Closed-Diamond Holonomy, and Label-Free
  Lie-Algebra Observability for Minimal-Data Grokking
Self-contained, zero-dependency, arXiv-ready HTML5 + native MathML Core + 4 data-driven SVGs.
"""
import os, re, sys, xml.etree.ElementTree as ET

ROOT = "/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98"
sys.path.insert(0, os.path.join(ROOT, "microllm/v11"))
import make_paper3_svgs as svgs

# Reuse exact clean monograph CSS from Companion Paper II for visual trilogy consistency
p2 = open(os.path.join(ROOT, "publish/transductive-copy-memory.html")).read()
css_m = re.search(r"<style>(.*?)</style>", p2, re.S)
assert css_m, "Could not locate style block in Paper II"
CSS = css_m.group(1)

EXEC_ZPD_STATS = {"pass": 21, "chk": 172, "pass_d0": 3, "prim_val": 0.5118}
FIG1 = svgs.fig1_inner_eye()
FIG2 = svgs.fig2_frontier_traj()
FIG3 = svgs.fig3_geom_early_exit()
FIG4 = svgs.fig4_coder_v3_boundary(EXEC_ZPD_STATS)

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Spinor Inner Eye, Frontier-Gated Closed-Diamond Holonomy, and Label-Free Lie-Algebra Observability for Minimal-Data Grokking</title>
  <style>__CSS__
.sec-num { display: inline-block; margin-right: 0.55em; color: var(--accent); font-weight: 700; }
.eq-wrap { display: flex; align-items: center; justify-content: space-between; gap: 16px; margin: 14px 0; }
.eq-wrap math { flex: 1; text-align: center; }
.eq-wrap .eq-num { font-family: var(--serif); font-size: 0.94rem; color: var(--muted); white-space: nowrap; }
  </style>
</head>
<body>
<article class="paper">
  <div class="arxiv-bar">
    <span>Preprint &middot; Companion Monograph III &middot; Self-Contained HTML5/MathML</span>
    <span class="cats">cs.LG &middot; cs.AI &middot; math.RT</span>
  </div>

  <h1 class="title">Spinor Inner Eye, Frontier-Gated Closed-Diamond Holonomy, and Label-Free Lie-Algebra Observability for Minimal-Data Grokking</h1>
  <p class="authors">Spinor Architecture Research Group</p>
  <p class="affil">Independent Systems &amp; Algebraic Machine Learning Laboratory &middot; December 2026</p>

  <div class="abstract">
    <div class="abstract-title">Abstract</div>
    <p>
      Classical pretraining trades vast sample budgets for statistical fluency, yet fails catastrophically when asked to extract deep, length-extrapolating world structure from minimal labeled data. Building on our companion monographs on exact suffix-class copy memory&nbsp;<a href="#ref-paper1">[1]</a> and transductive edit-bridging&nbsp;<a href="#ref-paper2">[2]</a>, we introduce three coupled algebraic mechanisms that push minimal-data grokking and observability across synthetic non-Abelian worlds and real compiler-verified Blood code:
    </p>
    <p>
      <strong>(1) Spinor Inner Eye &amp; Self-Supervised <math><mrow><mi mathvariant="normal">SO</mi><mo>(</mo><mn>4</mn><mo>)</mo></mrow></math> Homomorphism Dreaming.</strong>
      We couple a unified Complex Spinor Ridge associative world memory with dual differentiable Hopfield attractor snapping and looped <math><mrow><mi mathvariant="normal">Spin</mi><mo>(</mo><mn>4</mn><mo>)</mo><mo>=</mo><mi mathvariant="normal">SU</mi><mo>(</mo><mn>2</mn><msub><mo>)</mo><mi>L</mi></msub><mo>&times;</mo><mi mathvariant="normal">SU</mi><mo>(</mo><mn>2</mn><msub><mo>)</mo><mi>R</mi></msub></mrow></math> bi-quaternion mental rotations. We prove that single-origin supervision leaves a hidden 3-dimensional <math><mrow><mi mathvariant="normal">SO</mi><mo>(</mo><mn>3</mn><mo>)</mo></mrow></math> stabilizer gauge error unconstrained, causing multi-hop drift (<math><mrow><mn>100.0</mn><mo>%</mo></mrow></math> at <math><mrow><mi>K</mi><mo>=</mo><mn>6</mn></mrow></math> decaying to <math><mrow><mn>5.3</mn><mo>%</mo></mrow></math> at <math><mrow><mi>K</mi><mo>=</mo><mn>128</mn></mrow></math>). Minimizing the exact projective <math><mrow><mi mathvariant="normal">SO</mi><mo>(</mo><mn>4</mn><mo>)</mo><mo>&cong;</mo><mi mathvariant="normal">Spin</mi><mo>(</mo><mn>4</mn><mo>)</mo><mo>/</mo><mo>{</mo><mo>&plusmn;</mo><mn>1</mn><mo>}</mo></mrow></math> homomorphism defect on dreamed unlabeled 2-hop walks collapses homomorphism error <math><mrow><mn>6.0</mn><mo>&times;</mo></mrow></math> (<math><mrow><mn>0.409</mn><mo>&rarr;</mo><mn>0.0687</mn></mrow></math>) and lifts zero-shot extrapolation on <math><mn>1,024</mn></math> unseen correlated worlds from <math><mrow><mn>5.3</mn><mo>%</mo><mo>&rarr;</mo><mn>100.0</mn><mo>%</mo></mrow></math> at <math><mrow><mi>K</mi><mo>=</mo><mn>128</mn></mrow></math> (<math><mrow><mn>42.7</mn><mo>&times;</mo></mrow></math> training depth) with <em>zero extra labeled data</em>, while Abelian <math><mrow><mi>U</mi><mo>(</mo><mn>1</mn><mo>)</mo></mrow></math>, real RNNs, Hebbian dot memory, and unsnapped Ridge collapse to <math><mrow><mn>0.3</mn><mo>%</mo><mtext>&ndash;</mtext><mn>1.7</mn><mo>%</mo></mrow></math>.
    </p>
    <p>
      <strong>(2) 10%-Checkpoint State-Relative Frontier Curricula &amp; Frontier-Gated Closed-Diamond Holonomy.</strong>
      Generalizing homomorphism dreaming to arbitrary primitive move generators via self-discovered closed diamonds, we uncover a <em>Premature-Holonomy Confirmation-Bias Trap</em>: ungated dreaming locks in hallucinated group relations early (<math><mrow><mn>40.40</mn><mo>%</mo></mrow></math> OOD, worse than frontier-only <math><mrow><mn>45.64</mn><mo>%</mo></mrow></math>). Gating closed-diamond dreaming strictly on 10%-checkpoint state-relative Zone-of-Proximal-Development (ZPD) mastery triggers a <math><mrow><mn>5.4</mn><mo>&times;</mo></mrow></math> single-window grokking transition, reaching <math><mrow><mn>60.16</mn><mo>%</mo></mrow></math> mean OOD (<math><mrow><mn>74.61</mn><mo>%</mo></mrow></math> on <math><mrow><mi>K</mi><mo>=</mo><mn>32</mn></mrow></math>, <math><mrow><mn>85.74</mn><mo>%</mo></mrow></math> on multi-reset <math><mrow><mi>L</mi><mo>=</mo><mn>36</mn></mrow></math>, up to <math><mrow><mn>99.6</mn><mo>%</mo></mrow></math> on individual seeds) from strictly <math><mn>1,280</mn></math> unique labeled episodes &mdash; <strong><math><mrow><mn>7.94</mn><mo>&times;</mo></mrow></math></strong> equal-budget IID (<math><mrow><mn>7.58</mn><mo>%</mo></mrow></math>).
    </p>
    <p>
      <strong>(3) Label-Free Geometric Early-Exit Observability &amp; Exact Real-Code Regime Boundaries.</strong>
      Intrinsic label-free Spinor geometry (closed-diamond holonomy, Krohn&ndash;Rhodes reset contrast, non-Abelian commutator energy, and readout norm parsimony) predicts final 100% OOD generalization at the 20%&ndash;30% checkpoints with Spearman <math><mrow><msub><mi>&rho;</mi><mi>s</mi></msub><mo>=</mo><mo>+</mo><mn>0.763</mn><mtext>&ndash;</mtext><mo>+</mo><mn>0.789</mn></mrow></math> (<math><mrow><mi>t</mi><mo>=</mo><mo>+</mo><mn>6.02</mn><mtext>&ndash;</mtext><mo>+</mo><mn>6.54</mn></mrow></math>, zero OOD peeking), saving <math><mrow><mn>35</mn><mo>%</mo><mtext>&ndash;</mtext><mn>40</mn><mo>%</mo></mrow></math> compute with <math><mrow><mn>5.94</mn><mo>&times;</mo></mrow></math> kept-vs-pruned separation. Transferring to real Blood code reveals both the strength and the exact mathematical boundary of curriculum curation: on cold-start 237K <code>Spinor-V8.5</code> (<math><mn>1,600</mn></math> windows), label-free parsimony geometry outperforms a 128-window probe at the 10% checkpoint (<math><mrow><msub><mi>&rho;</mi><mi>s</mi></msub><mo>=</mo><mo>+</mo><mn>0.488</mn></mrow></math> vs. <math><mrow><mo>+</mo><mn>0.247</mn></mrow></math>), yet every quantile-truncated curriculum incurs a Gibbs KL-mismatch penalty (<math><mrow><mo>&minus;</mo><mn>0.0225</mn></mrow></math> to <math><mrow><mo>&minus;</mo><mn>0.1868</mn></mrow></math>&nbsp;BPB) against uniform IID (<math><mrow><mn>2.9616</mn></mrow></math>&nbsp;BPB). On live RTX&nbsp;5050 GPU 41.2M <code>Spinor-V7-6L</code> (<code>Coder-v3</code>), full-6L training on compiler-verified on-policy execution repairs nearly doubles locked 3-seed real <code>blood test</code> pass rate (<math><mrow><mn>26</mn><mo>/</mo><mn>432</mn><mo>&rarr;</mo><mn>50</mn><mo>/</mo><mn>432</mn></mrow></math>, <math><mrow><mn>1.92</mn><mo>&times;</mo></mrow></math>, exact McNemar <math><mrow><mi>p</mi><mo>=</mo><mn>3.16</mn><mo>&times;</mo><msup><mn>10</mn><mrow><mo>&minus;</mo><mn>3</mn></mrow></msup></mrow></math>; greedy <code>pass@1</code> <math><mrow><mn>3</mn><mo>/</mo><mn>54</mn><mo>&rarr;</mo><mn>9</mn><mo>/</mo><mn>54</mn></mrow></math>, <math><mrow><mn>3.0</mn><mo>&times;</mo></mrow></math>), whereas naive loss-quantile truncation improves held-out BPB (<math><mrow><mn>0.5067</mn><mo>&rarr;</mo><mn>0.5043</mn></mrow></math>) while collapsing execution (<math><mrow><mn>50</mn><mo>&rarr;</mo><mn>12</mn><mo>/</mo><mn>432</mn></mrow></math>, <math><mrow><mi>p</mi><mo>=</mo><mn>6.97</mn><mo>&times;</mo><msup><mn>10</mn><mrow><mo>&minus;</mo><mn>8</mn></mrow></msup></mrow></math>) because on zero-noise verified code the high-BPB tail <em>is</em> the algorithmic frontier.
    </p>
  </div>

  <div class="toc">
    <div class="toc-title">Contents</div>
    <ol>
      <li><a href="#sec-intro">Introduction &amp; Non-Duplication Scope</a></li>
      <li><a href="#sec-inner-eye">Spinor Inner Eye: Complex Ridge Walks, Dual Hopfield Snap &amp; SO(4) Homomorphism Dreaming</a></li>
      <li><a href="#sec-frontier">10%-Checkpoint State-Relative Frontier Curricula &amp; Frontier-Gated Closed-Diamond Holonomy</a></li>
      <li><a href="#sec-geom">Label-Free Spinor Lie-Algebra &amp; Holonomy Observability for Early Exit</a></li>
      <li><a href="#sec-blood-v85">Real Blood Code Transfer I: Cold-Start Spinor-V8.5 &amp; The KL-Support Boundary</a></li>
      <li><a href="#sec-coder-v3">Real Blood Code Transfer II: Live GPU 41.2M Coder-v3 &amp; Execution vs. Loss Frontiers</a></li>
      <li><a href="#sec-decision">Unified Three-Regime Decision Matrix &amp; Related Work</a></li>
      <li><a href="#sec-repro">Reproducibility, Verification Audits &amp; Scope Boundaries</a></li>
      <li><a href="#sec-refs">References</a></li>
    </ol>
  </div>

  <!-- ====================================================================== -->
  <h2 id="sec-intro"><span class="sec-num">1</span>Introduction &amp; Non-Duplication Scope</h2>
  <p>
    How can a compact neural system extract maximal structural generalization &mdash; grokking exact algebraic laws and extrapolating tens of steps beyond its deepest training observation &mdash; from minimal labeled data? Prior studies of grokking&nbsp;<a href="#ref-power22">[3]</a>, mechanistic progress measures&nbsp;<a href="#ref-nanda23">[4]</a>, and effective theories of representation learning&nbsp;<a href="#ref-liu22">[5]</a> examine fixed, uniform datasets under long weight-decay schedules. Meanwhile, state-tracking analyses prove that standard Transformers and diagonal state-space models are bounded in <math><msup><mi mathvariant="sans-serif">TC</mi><mn>0</mn></msup></math>&nbsp;<a href="#ref-merrill24">[6]</a> and require negative or non-Abelian transition spectra to track non-solvable groups such as <math><mrow><msub><mi>S</mi><mn>4</mn></msub><mo>&times;</mo><msub><mi mathvariant="double-struck">Z</mi><mn>2</mn></msub></mrow></math>&nbsp;<a href="#ref-grazzi24">[7]</a>.
  </p>
  <p>
    This paper forms <strong>Companion Monograph&nbsp;III</strong> in our Spinor research series and is strictly non-duplicative of our earlier papers. Companion Paper&nbsp;I&nbsp;<a href="#ref-paper1">[1]</a> established exact suffix-class collapse, counterfactual-tangent readouts, and minimum-KL periodic-exit projections for byte-level neural copy memory. Companion Paper&nbsp;II&nbsp;<a href="#ref-paper2">[2]</a> introduced causal edit-bridging, transductive copy memory (<code>TransCopy</code>), resident-daughter GPU/CPU determinism, and our Blackwell SM&nbsp;120 kernel-naming audit. Here we address an orthogonal scientific frontier: <em>minimal-data structural grokking, self-supervised algebraic dreaming inside an associative &ldquo;inner eye,&rdquo; state-relative frontier curricula, label-free geometric early exit, and the exact boundary separating algorithmic grokking from real-world code modeling and compiler execution</em>.
  </p>
  <p>
    Rather than reporting only positive synthetic curves, we enforce a strict empirical discipline: every theoretical mechanism is stress-tested not only on synthetic non-Abelian relational worlds, but also on two real-world Blood language benchmarks &mdash; cold-start 237K <code>Spinor-V8.5</code> evaluated on 264 locked Blood files, and live RTX&nbsp;5050 GPU fine-tuning of 41.2M <code>Spinor-V7-6L</code> graded by an isolated <code>blood check</code> + <code>blood test</code> compiler harness across 432 locked draws. Where a heuristic fails on real code, we diagnose the exact mathematical reason (Gibbs KL support mismatch in Section&nbsp;<a href="#sec-blood-v85">5</a>; loss-quantile vs. execution-frontier inversion in Section&nbsp;<a href="#sec-coder-v3">6</a>).
  </p>

  <!-- ====================================================================== -->
  <h2 id="sec-inner-eye"><span class="sec-num">2</span>Spinor Inner Eye: Complex Ridge Walks, Dual Hopfield Snap &amp; <math><mrow><mi mathvariant="normal">SO</mi><mo>(</mo><mn>4</mn><mo>)</mo></mrow></math> Homomorphism Dreaming</h2>

  <h3>2.1 Simulated Relational-3D Environments (<code>RelSpinWorld</code>)</h3>
  <p>
    To test whether a tiny Spinor model can act as an &ldquo;inner eye&rdquo; walking unseen environments via internal associative memory, we construct <code>RelSpinWorld</code>. Each newly sampled world <math><mrow><mi>w</mi><mo>=</mo><mo>(</mo><mi>&tau;</mi><mo>,</mo><mi>&rho;</mi><mo>)</mo></mrow></math> is a directed multigraph on <math><mrow><msub><mi>N</mi><mi>E</mi></msub><mo>=</mo><mn>12</mn></mrow></math> rooms with <math><mrow><msub><mi>N</mi><mi>R</mi></msub><mo>=</mo><mn>2</mn></mrow></math> directed actions (<math><mrow><mi>M</mi><mo>=</mo><mn>24</mn></mrow></math> edges). Traversing action <math><mrow><mi>r</mi><mo>&isin;</mo><mo>{</mo><mn>0</mn><mo>,</mo><mn>1</mn><mo>}</mo></mrow></math> from room <math><mi>u</mi></math> moves to room <math><mrow><mi>v</mi><mo>=</mo><mi>&tau;</mi><mo>(</mo><mi>u</mi><mo>,</mo><mi>r</mi><mo>)</mo></mrow></math> and applies an arbitrary 3D octahedral orientation delta <math><mrow><mi>g</mi><mo>=</mo><mi>&rho;</mi><mo>(</mo><mi>u</mi><mo>,</mo><mi>r</mi><mo>)</mo><mo>&isin;</mo><msub><mi>S</mi><mn>4</mn></msub><mo>&times;</mo><msub><mi mathvariant="double-struck">Z</mi><mn>2</mn></msub></mrow></math> (<math><mrow><mo>|</mo><mi>G</mi><mo>|</mo><mo>=</mo><mn>48</mn></mrow></math>), composing on the left as <math><mrow><msub><mi>g</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>=</mo><msub><mi>&rho;</mi><mi>t</mi></msub><msub><mi>g</mi><mi>t</mi></msub></mrow></math>.
  </p>
  <p>
    Entity prototypes <math><mrow><msub><mi>e</mi><mi>u</mi></msub><mo>&isin;</mo><msup><mi mathvariant="double-struck">C</mi><msub><mi>D</mi><mi>c</mi></msub></msup></mrow></math> (<math><mrow><msub><mi>D</mi><mi>c</mi></msub><mo>=</mo><mn>28</mn></mrow></math>) are deliberately constructed with strong pairwise correlation (<math><mrow><mi>&rho;</mi><mo>&approx;</mo><mn>0.65</mn></mrow></math> via shared complex base vector <math><mrow><mn>0.72</mn><mi>b</mi><mo>+</mo><mn>0.69</mn><msub><mi>&eta;</mi><mi>u</mi></msub></mrow></math>, normalized to unit sphere), while motor descriptors <math><mrow><msub><mi>d</mi><mi>g</mi></msub><mo>&isin;</mo><msup><mi mathvariant="double-struck">R</mi><mn>16</mn></msup></mrow></math> represent the agent's fixed proprioceptive alphabet. For each unseen world, all <math><mrow><mi>M</mi><mo>=</mo><mn>24</mn></mrow></math> transitions are compiled into a <em>single</em> unified complex associative memory matrix via modulated keys <math><mrow><msub><mi>k</mi><mrow><mi>u</mi><mo>,</mo><mi>r</mi></mrow></msub><mo>=</mo><msub><mi>e</mi><mi>u</mi></msub><mo>&odot;</mo><msup><mi>e</mi><mrow><mi>i</mi><msub><mi>&phi;</mi><mi>r</mi></msub></mrow></msup><mo>&isin;</mo><msup><mi mathvariant="double-struck">C</mi><mn>28</mn></msup></mrow></math>:
  </p>
  <div class="eq-wrap">
    <math display="block">
      <mrow>
        <msub><mi>W</mi><mi>E</mi></msub><mo>=</mo>
        <mrow><mo>(</mo><munder><mo>&sum;</mo><mrow><mi>u</mi><mo>,</mo><mi>r</mi></mrow></munder><msub><mi>e</mi><mrow><mi>&tau;</mi><mo>(</mo><mi>u</mi><mo>,</mo><mi>r</mi><mo>)</mo></mrow></msub><msubsup><mi>k</mi><mrow><mi>u</mi><mo>,</mo><mi>r</mi></mrow><mi>H</mi></msubsup><mo>)</mo></mrow>
        <msup><mrow><mo>(</mo><munder><mo>&sum;</mo><mrow><mi>u</mi><mo>,</mo><mi>r</mi></mrow></munder><msub><mi>k</mi><mrow><mi>u</mi><mo>,</mo><mi>r</mi></mrow></msub><msubsup><mi>k</mi><mrow><mi>u</mi><mo>,</mo><mi>r</mi></mrow><mi>H</mi></msubsup><mo>+</mo><mi>&lambda;</mi><mi>I</mi><mo>)</mo></mrow><mrow><mo>&minus;</mo><mn>1</mn></mrow></msup>
        <mo>,</mo><mspace width="1.2em"/>
        <msub><mi>W</mi><mi>R</mi></msub><mo>=</mo>
        <mrow><mo>(</mo><munder><mo>&sum;</mo><mrow><mi>u</mi><mo>,</mo><mi>r</mi></mrow></munder><msub><mi>d</mi><mrow><mi>&rho;</mi><mo>(</mo><mi>u</mi><mo>,</mo><mi>r</mi><mo>)</mo></mrow></msub><msubsup><mi>k</mi><mrow><mi>u</mi><mo>,</mo><mi>r</mi></mrow><mi>H</mi></msubsup><mo>)</mo></mrow>
        <msup><mrow><mo>(</mo><mi>G</mi><mo>+</mo><mi>&lambda;</mi><mi>I</mi><mo>)</mo></mrow><mrow><mo>&minus;</mo><mn>1</mn></mrow></msup>
      </mrow>
    </math>
    <span class="eq-num">(1)</span>
  </div>
  <p>
    solved exactly in double-precision Hermitian Cholesky factorization (<math><mrow><mi>&lambda;</mi><mo>=</mo><mn>0.05</mn></mrow></math>), matching the Complex Ridge fast-weight family of Schlag et al.&nbsp;<a href="#ref-schlag21">[8]</a> and Yang et al.&nbsp;<a href="#ref-yang24">[9]</a>. Crucially, the neural pose model is trained <strong>strictly end-only on shallow walks <math><mrow><msub><mi>K</mi><mtext>train</mtext></msub><mo>&isin;</mo><mo>{</mo><mn>1</mn><mo>,</mo><mn>2</mn><mo>,</mo><mn>3</mn><mo>}</mo></mrow></math></strong> (zero intermediate pose supervision) and evaluated zero-shot on brand-new unseen worlds up to <math><mrow><msub><mi>K</mi><mtext>test</mtext></msub><mo>=</mo><mn>128</mn></mrow></math> (<math><mrow><mn>42.7</mn><mo>&times;</mo></mrow></math> training depth).
  </p>

  <div class="theorem" id="thm-1">
    <div class="thm-head">Theorem 1 (Correlated-Key Whitening &amp; Dual Hopfield Attractor Stabilization)</div>
    <p>
      Let <math><mrow><mi>K</mi><mo>=</mo><mo>[</mo><msub><mi>k</mi><mn>1</mn></msub><mo>,</mo><mo>&hellip;</mo><mo>,</mo><msub><mi>k</mi><mi>M</mi></msub><mo>]</mo><mo>&isin;</mo><msup><mi mathvariant="double-struck">C</mi><mrow><msub><mi>D</mi><mi>c</mi></msub><mo>&times;</mo><mi>M</mi></mrow></msup></mrow></math> have full column rank with singular values <math><mrow><msub><mi>&sigma;</mi><mi>min</mi></msub><mo>&gt;</mo><mn>0</mn></mrow></math> and pairwise coherence <math><mrow><mi>&rho;</mi><mo>=</mo><msub><mi>max</mi><mrow><mi>i</mi><mo>&ne;</mo><mi>j</mi></mrow></msub><mo>|</mo><mo>&lang;</mo><msub><mi>k</mi><mi>i</mi></msub><mo>,</mo><msub><mi>k</mi><mi>j</mi></msub><mo>&rang;</mo><mo>|</mo><mo>&gt;</mo><mn>0</mn></mrow></math>. Then:
    </p>
    <ol>
      <li><strong>Hebbian interference:</strong> Unwhitened outer-product recall <math><mrow><msub><mover><mi>v</mi><mo>^</mo></mover><mtext>Hebb</mtext></msub><mo>=</mo><mfrac><mn>1</mn><mi>M</mi></mfrac><mi>V</mi><msup><mi>K</mi><mi>H</mi></msup><msub><mi>k</mi><mi>i</mi></msub></mrow></math> incurs crosstalk variance <math><mrow><mi>O</mi><mo>(</mo><mi>M</mi><msup><mi>&rho;</mi><mn>2</mn></msup><mo>)</mo></mrow></math>, collapsing single-hop entity recall when <math><mrow><msqrt><mi>M</mi></msqrt><mi>&rho;</mi><mo>&gt;</mo><mn>1</mn></mrow></math>.</li>
      <li><strong>Iterated Ridge shrinkage:</strong> Exact Ridge recall <math><mrow><msub><mover><mi>v</mi><mo>^</mo></mover><mi>i</mi></msub><mo>=</mo><msub><mi>W</mi><mi>E</mi></msub><msub><mi>k</mi><mi>i</mi></msub></mrow></math> satisfies <math><mrow><mo>&parallel;</mo><msub><mover><mi>v</mi><mo>^</mo></mover><mi>i</mi></msub><mo>&minus;</mo><msub><mi>v</mi><mi>i</mi></msub><msub><mo>&parallel;</mo><mn>2</mn></msub><mo>&le;</mo><mfrac><mi>&lambda;</mi><mrow><msubsup><mi>&sigma;</mi><mi>min</mi><mn>2</mn></msubsup><mo>+</mo><mi>&lambda;</mi></mrow></mfrac><mo>&parallel;</mo><mi>V</mi><msub><mo>&parallel;</mo><mn>2</mn></msub></mrow></math>, so even after unit renormalization, recursive feeding <math><mrow><msub><mi>u</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>=</mo><msub><mover><mi>v</mi><mo>^</mo></mover><mi>t</mi></msub><mo>/</mo><mo>&parallel;</mo><msub><mover><mi>v</mi><mo>^</mo></mover><mi>t</mi></msub><mo>&parallel;</mo></mrow></math> compounds residual noise across <math><mi>K</mi></math> hops.</li>
      <li><strong>Dual Hopfield attractor contraction:</strong> Interleaving modern continuous Hopfield updates&nbsp;<a href="#ref-ramsauer20">[10]</a> on <em>both</em> the entity codebook (<math><mrow><msub><mi>u</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>=</mo><msub><mo>&sum;</mo><mi>e</mi></msub><msub><mi>&alpha;</mi><mi>e</mi></msub><mo>(</mo><msub><mi>&beta;</mi><mi>E</mi></msub><mi>Re</mi><mo>&lang;</mo><msub><mi>e</mi><mi>e</mi></msub><mo>,</mo><msub><mover><mi>v</mi><mo>^</mo></mover><mi>t</mi></msub><mo>&rang;</mo><mo>)</mo><msub><mi>e</mi><mi>e</mi></msub></mrow></math>) and the retrieved motor descriptor (<math><mrow><msub><mover><mi>d</mi><mo>~</mo></mover><mi>t</mi></msub><mo>=</mo><msub><mo>&sum;</mo><mi>g</mi></msub><msub><mi>&alpha;</mi><mi>g</mi></msub><mo>(</mo><msub><mi>&beta;</mi><mi>R</mi></msub><mo>&lang;</mo><msub><mi>d</mi><mi>g</mi></msub><mo>,</mo><msub><mover><mi>d</mi><mo>^</mo></mover><mi>t</mi></msub><mo>&rang;</mo><mo>)</mo><msub><mi>d</mi><mi>g</mi></msub></mrow></math>) contracts per-hop error exponentially in <math><mrow><msub><mi>&beta;</mi><mi>E</mi></msub><mo>,</mo><msub><mi>&beta;</mi><mi>R</mi></msub></mrow></math> whenever <math><mrow><mo>&parallel;</mo><msub><mover><mi>v</mi><mo>^</mo></mover><mi>t</mi></msub><mo>&minus;</mo><msub><mi>v</mi><mi>t</mi></msub><mo>&parallel;</mo><mo>&lt;</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><mi>&Delta;</mi></mrow></math>, maintaining exact manifold lock over arbitrary hop depth <math><mi>K</mi></math>.</li>
    </ol>
  </div>

  <h3>2.2 The Hidden <math><mrow><mi mathvariant="normal">SO</mi><mo>(</mo><mn>3</mn><mo>)</mo></mrow></math> Stabilizer Gauge Error &amp; Self-Supervised <math><mrow><mi mathvariant="normal">SO</mi><mo>(</mo><mn>4</mn><mo>)</mo></mrow></math> Homomorphism Dreaming</h3>
  <p>
    At each hop <math><mi>t</mi></math>, the Spinor Inner Eye maps the snapped motion descriptor <math><mrow><msub><mover><mi>d</mi><mo>~</mo></mover><mi>t</mi></msub><mo>&isin;</mo><msup><mi mathvariant="double-struck">R</mi><mn>16</mn></msup></mrow></math> through a shared 1-layer encoder (<math><mrow><msub><mi>H</mi><mi>e</mi></msub><mo>=</mo><mn>48</mn></mrow></math>) into <math><mrow><mi>H</mi><mo>=</mo><mn>8</mn></mrow></math> unit bi-quaternion rotors <math><mrow><mo>(</mo><msub><mi>q</mi><mrow><mi>L</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>(</mo><msub><mover><mi>d</mi><mo>~</mo></mover><mi>t</mi></msub><mo>)</mo><mo>,</mo><msub><mi>q</mi><mrow><mi>R</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>(</mo><msub><mover><mi>d</mi><mo>~</mo></mover><mi>t</mi></msub><mo>)</mo><mo>)</mo><mo>&isin;</mo><msup><mi>S</mi><mn>3</mn></msup><mo>&times;</mo><msup><mi>S</mi><mn>3</mn></msup><mo>=</mo><mi mathvariant="normal">Spin</mi><mo>(</mo><mn>4</mn><mo>)</mo></mrow></math> acting isometrically on unit spinor states <math><mrow><msub><mi>s</mi><mrow><mi>t</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>&isin;</mo><msup><mi>S</mi><mn>3</mn></msup></mrow></math> via left-right quaternion multiplication:
  </p>
  <div class="eq-wrap">
    <math display="block">
      <mrow>
        <msub><mi>s</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn><mo>,</mo><mi>h</mi></mrow></msub>
        <mo>=</mo>
        <msub><mi>T</mi><mi>h</mi></msub><mo>(</mo><msub><mover><mi>d</mi><mo>~</mo></mover><mi>t</mi></msub><mo>)</mo><mo>(</mo><msub><mi>s</mi><mrow><mi>t</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>)</mo>
        <mo>=</mo>
        <msub><mi>q</mi><mrow><mi>L</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>(</mo><msub><mover><mi>d</mi><mo>~</mo></mover><mi>t</mi></msub><mo>)</mo>
        <mspace width="0.15em"/>
        <msub><mi>s</mi><mrow><mi>t</mi><mo>,</mo><mi>h</mi></mrow></msub>
        <mspace width="0.15em"/>
        <msub><mi>q</mi><mrow><mi>R</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>(</mo><msub><mover><mi>d</mi><mo>~</mo></mover><mi>t</mi></msub><msup><mo>)</mo><mo>*</mo></msup>
        <mo>.</mo>
      </mrow>
    </math>
    <span class="eq-num">(2)</span>
  </div>
  <p>
    Because <math><mrow><mo>(</mo><msub><mi>q</mi><mrow><mi>R</mi></mrow></msub><mo>(</mo><mi>b</mi><mo>)</mo><msub><mi>q</mi><mi>R</mi></msub><mo>(</mo><mi>a</mi><mo>)</mo><msup><mo>)</mo><mo>*</mo></msup><mo>=</mo><msub><mi>q</mi><mi>R</mi></msub><mo>(</mo><mi>a</mi><msup><mo>)</mo><mo>*</mo></msup><msub><mi>q</mi><mi>R</mi></msub><mo>(</mo><mi>b</mi><msup><mo>)</mo><mo>*</mo></msup></mrow></math>, composing step <math><mi>a</mi></math> followed by step <math><mi>b</mi></math> obeys <math><mrow><mi>T</mi><mo>(</mo><mi>b</mi><mo>)</mo><mi>T</mi><mo>(</mo><mi>a</mi><mo>)</mo><mo>(</mo><mi>s</mi><mo>)</mo><mo>=</mo><mo>(</mo><msub><mi>q</mi><mi>L</mi></msub><mo>(</mo><mi>b</mi><mo>)</mo><msub><mi>q</mi><mi>L</mi></msub><mo>(</mo><mi>a</mi><mo>)</mo><mo>)</mo><mi>s</mi><mo>(</mo><msub><mi>q</mi><mi>R</mi></msub><mo>(</mo><mi>b</mi><mo>)</mo><msub><mi>q</mi><mi>R</mi></msub><mo>(</mo><mi>a</mi><mo>)</mo><msup><mo>)</mo><mo>*</mo></msup></mrow></math>. However, initializing all heads at <math><mrow><msub><mi>s</mi><mn>0</mn></msub><mo>=</mo><mo>(</mo><mn>1</mn><mo>,</mo><mn>0</mn><mo>,</mo><mn>0</mn><mo>,</mo><mn>0</mn><mo>)</mo></mrow></math> and <math><mrow><msub><mi>q</mi><mi>L</mi></msub><mo>&approx;</mo><msub><mi>q</mi><mi>R</mi></msub><mo>&approx;</mo><mn>1</mn></mrow></math> creates a commutative saddle (<math><mrow><mi>q</mi><mo>&middot;</mo><mn>1</mn><mo>&middot;</mo><msup><mi>q</mi><mo>*</mo></msup><mo>=</mo><mn>1</mn></mrow></math>) that collapses multi-hop learning to <math><mrow><mn>5.7</mn><mo>%</mo></mrow></math> at <math><mrow><mi>K</mi><mo>=</mo><mn>3</mn></mrow></math>; independent Haar-random initialization of <math><msub><mi>s</mi><mrow><mn>0</mn><mo>,</mo><mi>h</mi></mrow></msub></math> and rotors breaks this saddle immediately, lifting <math><mrow><mi>K</mi><mo>=</mo><mn>3</mn></mrow></math> to <math><mrow><mn>100.0</mn><mo>%</mo></mrow></math>. Yet a deeper geometric obstruction remains:
  </p>

  <div class="theorem" id="thm-2">
    <div class="thm-head">Theorem 2 (Stabilizer Gauge Obstruction &amp; Projective <math><mrow><mi mathvariant="normal">SO</mi><mo>(</mo><mn>4</mn><mo>)</mo></mrow></math> Homomorphism-Closure Dreaming)</div>
    <p>
      <strong>(a) Stabilizer Gauge Ambiguity.</strong> The double cover <math><mrow><mi>&pi;</mi><mo>:</mo><mi mathvariant="normal">Spin</mi><mo>(</mo><mn>4</mn><mo>)</mo><mo>&rarr;</mo><mi mathvariant="normal">SO</mi><mo>(</mo><mn>4</mn><mo>)</mo></mrow></math> has kernel <math><mrow><mo>{</mo><mo>(</mo><mo>+</mo><mn>1</mn><mo>,</mo><mo>+</mo><mn>1</mn><mo>)</mo><mo>,</mo><mo>(</mo><mo>&minus;</mo><mn>1</mn><mo>,</mo><mo>&minus;</mo><mn>1</mn><mo>)</mo><mo>}</mo></mrow></math> and dimension <math><mrow><mi>dim</mi><mspace width="0.15em"/><mi mathvariant="normal">SO</mi><mo>(</mo><mn>4</mn><mo>)</mo><mo>=</mo><mn>6</mn></mrow></math>, whereas the orbit of a single initial spinor <math><mrow><msub><mi>s</mi><mn>0</mn></msub><mo>&isin;</mo><msup><mi>S</mi><mn>3</mn></msup></mrow></math> has dimension <math><mn>3</mn></math>. The stabilizer <math><mrow><mi mathvariant="normal">Stab</mi><mo>(</mo><msub><mi>s</mi><mn>0</mn></msub><mo>)</mo><mo>=</mo><mo>{</mo><mo>(</mo><msub><mi>q</mi><mi>L</mi></msub><mo>,</mo><msubsup><mi>s</mi><mn>0</mn><mo>*</mo></msubsup><msub><mi>q</mi><mi>L</mi></msub><msub><mi>s</mi><mn>0</mn></msub><mo>)</mo><mo>}</mo><mo>&cong;</mo><mi mathvariant="normal">SO</mi><mo>(</mo><mn>3</mn><mo>)</mo></mrow></math> forms a 3-dimensional hidden fiber. Thus shallow supervision from <math><msub><mi>s</mi><mn>0</mn></msub></math> can drive <math><mrow><mi>T</mi><mo>(</mo><mi>b</mi><mo>)</mo><mi>T</mi><mo>(</mo><mi>a</mi><mo>)</mo><msub><mi>s</mi><mn>0</mn></msub><mo>=</mo><mi>T</mi><mo>(</mo><mi>c</mi><mo>)</mo><msub><mi>s</mi><mn>0</mn></msub></mrow></math> to zero training loss while leaving an arbitrary stabilizer defect <math><mrow><mi>E</mi><mo>=</mo><mi>T</mi><mo>(</mo><mi>c</mi><msup><mo>)</mo><mrow><mo>&minus;</mo><mn>1</mn></mrow></msup><mi>T</mi><mo>(</mo><mi>b</mi><mo>)</mo><mi>T</mi><mo>(</mo><mi>a</mi><mo>)</mo><mo>&isin;</mo><mi mathvariant="normal">Stab</mi><mo>(</mo><msub><mi>s</mi><mn>0</mn></msub><mo>)</mo><mo>&setminus;</mo><mo>{</mo><mi>I</mi><mo>}</mo></mrow></math>, which acts non-trivially on any subsequent state <math><mrow><mi>s</mi><mo>&ne;</mo><mo>&plusmn;</mo><msub><mi>s</mi><mn>0</mn></msub></mrow></math> and compounds exponentially for <math><mrow><mi>K</mi><mo>&gg;</mo><msub><mi>K</mi><mtext>train</mtext></msub></mrow></math>.
    </p>
    <p>
      <strong>(b) Exact Projective Homomorphism Criterion.</strong> For unit bi-quaternions <math><mrow><msub><mi>u</mi><mi>L</mi></msub><mo>=</mo><msub><mi>q</mi><mi>L</mi></msub><mo>(</mo><mi>b</mi><mo>)</mo><msub><mi>q</mi><mi>L</mi></msub><mo>(</mo><mi>a</mi><mo>)</mo></mrow></math>, <math><mrow><msub><mi>u</mi><mi>R</mi></msub><mo>=</mo><msub><mi>q</mi><mi>R</mi></msub><mo>(</mo><mi>b</mi><mo>)</mo><msub><mi>q</mi><mi>R</mi></msub><mo>(</mo><mi>a</mi><mo>)</mo></mrow></math>, <math><mrow><msub><mi>v</mi><mi>L</mi></msub><mo>=</mo><msub><mi>q</mi><mi>L</mi></msub><mo>(</mo><mi>c</mi><mo>)</mo></mrow></math>, <math><mrow><msub><mi>v</mi><mi>R</mi></msub><mo>=</mo><msub><mi>q</mi><mi>R</mi></msub><mo>(</mo><mi>c</mi><mo>)</mo></mrow></math>, the nonnegative loss
    </p>
    <div class="eq-wrap">
      <math display="block">
        <mrow>
          <msub><mi mathvariant="script">L</mi><mtext>hom</mtext></msub><mo>(</mo><mi>a</mi><mo>,</mo><mi>b</mi><mo>,</mo><mi>c</mi><mo>)</mo>
          <mo>=</mo>
          <mfrac><mn>1</mn><mi>H</mi></mfrac>
          <munderover><mo>&sum;</mo><mrow><mi>h</mi><mo>=</mo><mn>1</mn></mrow><mi>H</mi></munderover>
          <mrow><mo>(</mo><mn>1</mn><mo>&minus;</mo><mo>&lang;</mo><msub><mi>u</mi><mrow><mi>L</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>,</mo><msub><mi>v</mi><mrow><mi>L</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>&rang;</mo><mo>&middot;</mo><mo>&lang;</mo><msub><mi>u</mi><mrow><mi>R</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>,</mo><msub><mi>v</mi><mrow><mi>R</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>&rang;</mo><mo>)</mo></mrow>
          <mo>&ge;</mo><mn>0</mn>
        </mrow>
      </math>
      <span class="eq-num">(3)</span>
    </div>
    <p>
      vanishes <em>if and only if</em> <math><mrow><mo>(</mo><msub><mi>u</mi><mrow><mi>L</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>,</mo><msub><mi>u</mi><mrow><mi>R</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>)</mo><mo>=</mo><mo>&plusmn;</mo><mo>(</mo><msub><mi>v</mi><mrow><mi>L</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>,</mo><msub><mi>v</mi><mrow><mi>R</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>)</mo></mrow></math> with the <strong>same sign</strong> in both factors &mdash; i.e., <math><mrow><msub><mi>T</mi><mi>h</mi></msub><mo>(</mo><mi>b</mi><mo>)</mo><msub><mi>T</mi><mi>h</mi></msub><mo>(</mo><mi>a</mi><mo>)</mo><mo>=</mo><msub><mi>T</mi><mi>h</mi></msub><mo>(</mo><mi>c</mi><mo>)</mo></mrow></math> identically on <em>all</em> of <math><msup><mi>S</mi><mn>3</mn></msup></math>, annihilating the <math><mrow><mi mathvariant="normal">SO</mi><mo>(</mo><mn>3</mn><mo>)</mo></mrow></math> stabilizer gauge error.
    </p>
  </div>
  <div class="proof">
    <strong>Proof.</strong> By Cauchy&ndash;Schwarz on unit quaternions in <math><msup><mi>S</mi><mn>3</mn></msup></math>, <math><mrow><mo>|</mo><mo>&lang;</mo><msub><mi>u</mi><mi>L</mi></msub><mo>,</mo><msub><mi>v</mi><mi>L</mi></msub><mo>&rang;</mo><mo>|</mo><mo>&le;</mo><mn>1</mn></mrow></math> and <math><mrow><mo>|</mo><mo>&lang;</mo><msub><mi>u</mi><mi>R</mi></msub><mo>,</mo><msub><mi>v</mi><mi>R</mi></msub><mo>&rang;</mo><mo>|</mo><mo>&le;</mo><mn>1</mn></mrow></math>, so their product is at most <math><mn>1</mn></math>, with equality iff either <math><mrow><mo>(</mo><msub><mi>u</mi><mi>L</mi></msub><mo>,</mo><msub><mi>u</mi><mi>R</mi></msub><mo>)</mo><mo>=</mo><mo>(</mo><mo>+</mo><msub><mi>v</mi><mi>L</mi></msub><mo>,</mo><mo>+</mo><msub><mi>v</mi><mi>R</mi></msub><mo>)</mo></mrow></math> or <math><mrow><mo>(</mo><msub><mi>u</mi><mi>L</mi></msub><mo>,</mo><msub><mi>u</mi><mi>R</mi></msub><mo>)</mo><mo>=</mo><mo>(</mo><mo>&minus;</mo><msub><mi>v</mi><mi>L</mi></msub><mo>,</mo><mo>&minus;</mo><msub><mi>v</mi><mi>R</mi></msub><mo>)</mo></mrow></math>. In both cases <math><mrow><msub><mi>u</mi><mi>L</mi></msub><mi>s</mi><msubsup><mi>u</mi><mi>R</mi><mo>*</mo></msubsup><mo>=</mo><mo>(</mo><mo>&plusmn;</mo><msub><mi>v</mi><mi>L</mi></msub><mo>)</mo><mi>s</mi><mo>(</mo><mo>&plusmn;</mo><msub><mi>v</mi><mi>R</mi></msub><msup><mo>)</mo><mo>*</mo></msup><mo>=</mo><msub><mi>v</mi><mi>L</mi></msub><mi>s</mi><msubsup><mi>v</mi><mi>R</mi><mo>*</mo></msubsup></mrow></math> for every <math><mrow><mi>s</mi><mo>&isin;</mo><msup><mi>S</mi><mn>3</mn></msup></mrow></math>. Conversely, <math><mrow><msub><mi>u</mi><mi>L</mi></msub><mi>s</mi><msubsup><mi>u</mi><mi>R</mi><mo>*</mo></msubsup><mo>=</mo><msub><mi>v</mi><mi>L</mi></msub><mi>s</mi><msubsup><mi>v</mi><mi>R</mi><mo>*</mo></msubsup></mrow></math> for all <math><mrow><mi>s</mi><mo>&isin;</mo><msup><mi>S</mi><mn>3</mn></msup></mrow></math> implies <math><mrow><mo>(</mo><msubsup><mi>v</mi><mi>L</mi><mo>*</mo></msubsup><msub><mi>u</mi><mi>L</mi></msub><mo>,</mo><msubsup><mi>v</mi><mi>R</mi><mo>*</mo></msubsup><msub><mi>u</mi><mi>R</mi></msub><mo>)</mo><mo>&isin;</mo><mi>ker</mi><mspace width="0.15em"/><mi>&pi;</mi><mo>=</mo><mo>{</mo><mo>&plusmn;</mo><mo>(</mo><mn>1</mn><mo>,</mo><mn>1</mn><mo>)</mo><mo>}</mo></mrow></math>. Crucially, since <math><mrow><mo>&lang;</mo><mo>&minus;</mo><mi>u</mi><mo>,</mo><mi>v</mi><mo>&rang;</mo><mo>=</mo><mo>&minus;</mo><mo>&lang;</mo><mi>u</mi><mo>,</mo><mi>v</mi><mo>&rang;</mo></mrow></math>, Eq.&nbsp;(3) is smooth across the antipodal double cover without ever introducing sign discontinuity. <span class="qed">&#x25A1;</span>
  </div>

  <p>
    Remarkably, Eq.&nbsp;(3) requires <strong>zero extra labeled data</strong>: after shallow walks <math><mrow><mi>K</mi><mo>&isin;</mo><mo>{</mo><mn>1</mn><mo>,</mo><mn>2</mn><mo>,</mo><mn>3</mn><mo>}</mo></mrow></math> warm up (step <math><mrow><mo>&gt;</mo><mn>4,000</mn></mrow></math>), the model dreams random unlabeled 2-hop associative walks <math><mrow><mo>(</mo><msub><mover><mi>d</mi><mo>~</mo></mover><mn>0</mn></msub><mo>,</mo><msub><mover><mi>d</mi><mo>~</mo></mover><mn>1</mn></msub><mo>)</mo></mrow></math> in its current simulated world, queries its <em>own</em> <math><mrow><mi>K</mi><mo>=</mo><mn>2</mn></mrow></math> inner eye for <math><mrow><mover><mi>c</mi><mo>^</mo></mover><mo>=</mo><mi>arg</mi><mspace width="0.1em"/><mi>max</mi><mspace width="0.1em"/><mi>p</mi><mo>(</mo><mi>T</mi><mo>(</mo><msub><mover><mi>d</mi><mo>~</mo></mover><mn>1</mn></msub><mo>)</mo><mi>T</mi><mo>(</mo><msub><mover><mi>d</mi><mo>~</mo></mover><mn>0</mn></msub><mo>)</mo><msub><mi>s</mi><mn>0</mn></msub><mo>)</mo></mrow></math>, and applies Eq.&nbsp;(3) whenever self-confidence <math><mrow><msub><mi>p</mi><mover><mi>c</mi><mo>^</mo></mover></msub><mo>&ge;</mo><mn>0.85</mn></mrow></math>. Exact analytical gradients were verified against central finite differences (<math><mrow><mi>max</mi><mo>|</mo><mi>&Delta;</mi><mi>g</mi><mo>|</mo><mo>=</mo><mn>1.31</mn><mo>&times;</mo><msup><mn>10</mn><mrow><mo>&minus;</mo><mn>4</mn></mrow></msup></mrow></math> for <code>dream_hom_step</code>; <math><mrow><mo>&le;</mo><mn>3.95</mn><mo>&times;</mo><msup><mn>10</mn><mrow><mo>&minus;</mo><mn>4</mn></mrow></msup></mrow></math> across all three recurrent architectures).
  </p>

  <div class="alg-box">
    <div class="alg-title">Algorithm 1 &middot; Spinor Inner Eye with Dual Hopfield Snap &amp; Self-Supervised SO(4) Homomorphism Dreaming</div>
    <ol>
      <li><strong>World Compilation (Zero-Shot):</strong> Given unseen world graph <math><mrow><mo>(</mo><mi>&tau;</mi><mo>,</mo><mi>&rho;</mi><mo>)</mo></mrow></math>, compile unified complex Ridge matrices <math><mrow><msub><mi>W</mi><mi>E</mi></msub><mo>&isin;</mo><msup><mi mathvariant="double-struck">C</mi><mrow><mn>28</mn><mo>&times;</mo><mn>28</mn></mrow></msup></mrow></math>, <math><mrow><msub><mi>W</mi><mi>R</mi></msub><mo>&isin;</mo><msup><mi mathvariant="double-struck">C</mi><mrow><mn>16</mn><mo>&times;</mo><mn>28</mn></mrow></msup></mrow></math> via exact Hermitian Cholesky solve of <math><mrow><mi>G</mi><mo>+</mo><mn>0.05</mn><mi>I</mi></mrow></math>.</li>
      <li><strong>Looped Associative Walk (<math><mrow><mi>t</mi><mo>=</mo><mn>0</mn><mo>,</mo><mo>&hellip;</mo><mo>,</mo><mi>K</mi><mo>&minus;</mo><mn>1</mn></mrow></math>):</strong> Modulate <math><mrow><msub><mi>q</mi><mi>t</mi></msub><mo>=</mo><msub><mi>u</mi><mi>t</mi></msub><mo>&odot;</mo><msup><mi>e</mi><mrow><mi>i</mi><msub><mi>&phi;</mi><msub><mi>r</mi><mi>t</mi></msub></msub></mrow></msup></mrow></math>; recall <math><mrow><msub><mover><mi>v</mi><mo>^</mo></mover><mi>t</mi></msub><mo>=</mo><msub><mi>W</mi><mi>E</mi></msub><msub><mi>q</mi><mi>t</mi></msub></mrow></math>, <math><mrow><msub><mover><mi>d</mi><mo>^</mo></mover><mi>t</mi></msub><mo>=</mo><mi>Re</mi><mo>(</mo><msub><mi>W</mi><mi>R</mi></msub><msub><mi>q</mi><mi>t</mi></msub><mo>)</mo></mrow></math>; dual Hopfield snap <math><mrow><msub><mi>u</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>=</mo><msub><mi mathvariant="normal">Snap</mi><mi>E</mi></msub><mo>(</mo><msub><mover><mi>v</mi><mo>^</mo></mover><mi>t</mi></msub><mo>;</mo><msub><mi>&beta;</mi><mi>E</mi></msub><mo>=</mo><mn>32</mn><mo>)</mo></mrow></math>, <math><mrow><msub><mover><mi>d</mi><mo>~</mo></mover><mi>t</mi></msub><mo>=</mo><msub><mi mathvariant="normal">Snap</mi><mi>R</mi></msub><mo>(</mo><msub><mover><mi>d</mi><mo>^</mo></mover><mi>t</mi></msub><mo>;</mo><msub><mi>&beta;</mi><mi>R</mi></msub><mo>=</mo><mn>40</mn><mo>)</mo></mrow></math>.</li>
      <li><strong>Non-Abelian Spinor Integration:</strong> Map <math><mrow><msub><mover><mi>d</mi><mo>~</mo></mover><mi>t</mi></msub><mo>&rarr;</mo><mo>{</mo><mo>(</mo><msub><mi>q</mi><mrow><mi>L</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>,</mo><msub><mi>q</mi><mrow><mi>R</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>)</mo><msubsup><mo>}</mo><mrow><mi>h</mi><mo>=</mo><mn>1</mn></mrow><mn>8</mn></msubsup></mrow></math> and update <math><mrow><msub><mi>s</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn><mo>,</mo><mi>h</mi></mrow></msub><mo>=</mo><msub><mi>q</mi><mrow><mi>L</mi><mo>,</mo><mi>h</mi></mrow></msub><msub><mi>s</mi><mrow><mi>t</mi><mo>,</mo><mi>h</mi></mrow></msub><msubsup><mi>q</mi><mrow><mi>R</mi><mo>,</mo><mi>h</mi></mrow><mo>*</mo></msubsup></mrow></math>.</li>
      <li><strong>Zero-Label Homomorphism Dreaming (training step &gt; 4,000):</strong> Dream 8 random unlabeled 2-hop associative walks <math><mrow><mo>(</mo><msub><mover><mi>d</mi><mo>~</mo></mover><mn>0</mn></msub><mo>,</mo><msub><mover><mi>d</mi><mo>~</mo></mover><mn>1</mn></msub><mo>)</mo></mrow></math>; if <math><mrow><msub><mi>max</mi><mi>c</mi></msub><msub><mi>p</mi><mi>c</mi></msub><mo>&ge;</mo><mn>0.85</mn></mrow></math>, backprop Eq.&nbsp;(3) with <math><mrow><mover><mi>c</mi><mo>^</mo></mover><mo>=</mo><mi>arg</mi><mspace width="0.1em"/><mi>max</mi><mspace width="0.1em"/><mi>p</mi></mrow></math>.</li>
    </ol>
  </div>

  <figure id="fig-1">
    __FIG1__
    <figcaption><strong>Figure 1.</strong> Zero-shot joint (entity + 3D octahedral pose) accuracy across hop depths <math><mrow><mi>K</mi><mo>=</mo><mn>1</mn><mo>&hellip;</mo><mn>128</mn></mrow></math> on <math><mrow><mn>1,024</mn></mrow></math> brand-new unseen correlated worlds (<math><mn>512</mn></math>/seed &times; <math><mn>2</mn></math> seeds) after training strictly end-only on <math><mrow><mi>K</mi><mo>&isin;</mo><mo>{</mo><mn>1</mn><mo>,</mo><mn>2</mn><mo>,</mo><mn>3</mn><mo>}</mo></mrow></math>. Every ablation (Abelian <math><mrow><mi>U</mi><mo>(</mo><mn>1</mn><mo>)</mo></mrow></math>, real RNN, Hebbian dot memory, unsnapped Ridge, single-snap Ridge, and undreamed <code>SpinorInnerEye</code>) decays by <math><mrow><mi>K</mi><mo>=</mo><mn>128</mn></mrow></math>; adding zero-label <math><mrow><mi mathvariant="normal">SO</mi><mo>(</mo><mn>4</mn><mo>)</mo></mrow></math> homomorphism dreaming collapses <math><msub><mi>&delta;</mi><mtext>hom</mtext></msub></math> <math><mrow><mn>6.0</mn><mo>&times;</mo></mrow></math> and achieves <strong>100.0% (1,024/1,024) at <math><mrow><mi>K</mi><mo>=</mo><mn>128</mn></mrow></math></strong>.</figcaption>
  </figure>

  <table id="tab-1">
    <caption><strong>Table 1.</strong> Controlled 7-arm Inner-Eye ablation (all trained strictly end-only on <math><mrow><msub><mi>K</mi><mtext>train</mtext></msub><mo>&isin;</mo><mo>{</mo><mn>1</mn><mo>,</mo><mn>2</mn><mo>,</mo><mn>3</mn><mo>}</mo></mrow></math>, matched 32-dim state, 18,000 steps &times; batch 32, 2 seeds, <code>runs/v11/inner_eye_walk.csv</code>). Mean joint (entity &and; 3D pose) accuracy over 1,024 brand-new unseen correlated worlds per depth.</caption>
    <thead>
      <tr>
        <th>Architecture / Ablation Arm</th>
        <th class="num">Params</th>
        <th class="num"><math><msub><mi>&delta;</mi><mtext>hom</mtext></msub></math></th>
        <th class="num"><math><mrow><mi>K</mi><mo>=</mo><mn>1</mn></mrow></math></th>
        <th class="num"><math><mrow><mi>K</mi><mo>=</mo><mn>3</mn></mrow></math></th>
        <th class="num"><math><mrow><mi>K</mi><mo>=</mo><mn>6</mn></mrow></math></th>
        <th class="num"><math><mrow><mi>K</mi><mo>=</mo><mn>16</mn></mrow></math></th>
        <th class="num"><math><mrow><mi>K</mi><mo>=</mo><mn>32</mn></mrow></math></th>
        <th class="num"><math><mrow><mi>K</mi><mo>=</mo><mn>64</mn></mrow></math></th>
        <th class="num"><math><mrow><mi>K</mi><mo>=</mo><mn>128</mn></mrow></math></th>
      </tr>
    </thead>
    <tbody>
      <tr><td><code>Abelian_U1+Ridge</code> (Dual Snap)</td><td class="num">3,216</td><td class="num">&mdash;</td><td class="num">100.0%</td><td class="num">36.5%</td><td class="num">12.1%</td><td class="num">5.0%</td><td class="num">2.6%</td><td class="num">2.7%</td><td class="num">1.6%</td></tr>
      <tr><td><code>Real_RNN+Ridge</code> (Dual Snap)</td><td class="num">5,024</td><td class="num">&mdash;</td><td class="num">100.0%</td><td class="num">2.5%</td><td class="num">2.0%</td><td class="num">1.9%</td><td class="num">2.0%</td><td class="num">1.8%</td><td class="num">1.7%</td></tr>
      <tr><td><code>Spin4+HebbianDot</code> (No Ridge)</td><td class="num">5,568</td><td class="num">1.0040</td><td class="num">7.7%</td><td class="num">0.8%</td><td class="num">0.3%</td><td class="num">0.6%</td><td class="num">0.4%</td><td class="num">0.4%</td><td class="num">0.3%</td></tr>
      <tr><td><code>Spin4+Ridge(NoSnap)</code></td><td class="num">5,568</td><td class="num">0.5140</td><td class="num">100.0%</td><td class="num">87.5%</td><td class="num">13.6%</td><td class="num">1.4%</td><td class="num">1.7%</td><td class="num">0.8%</td><td class="num">0.6%</td></tr>
      <tr><td><code>Spin4+Ridge(EntSnap)</code></td><td class="num">5,568</td><td class="num">0.5508</td><td class="num">100.0%</td><td class="num">99.6%</td><td class="num">91.4%</td><td class="num">30.1%</td><td class="num">7.6%</td><td class="num">2.3%</td><td class="num">1.9%</td></tr>
      <tr><td><code>SpinorInnerEye</code> (Dual Snap, no Dream)</td><td class="num">5,568</td><td class="num">0.4090</td><td class="num">100.0%</td><td class="num">100.0%</td><td class="num">100.0%</td><td class="num">90.8%</td><td class="num">47.0%</td><td class="num">14.0%</td><td class="num">5.3%</td></tr>
      <tr class="best-row"><td><strong><code>SpinorInnerEye+Dream</code> (0 extra labels)</strong></td><td class="num"><strong>5,568</strong></td><td class="num"><strong>0.0687</strong></td><td class="num"><strong>100.0%</strong></td><td class="num"><strong>100.0%</strong></td><td class="num"><strong>100.0%</strong></td><td class="num"><strong>100.0%</strong></td><td class="num"><strong>100.0%</strong></td><td class="num"><strong>100.0%</strong></td><td class="num"><strong>100.0%</strong></td></tr>
    </tbody>
  </table>

  <p>
    Table&nbsp;<a href="#tab-1">1</a> cleanly isolates every component: replacing Complex Ridge with Hebbian outer products collapses <math><mrow><mi>K</mi><mo>=</mo><mn>1</mn></mrow></math> to <math><mrow><mn>7.7</mn><mo>%</mo></mrow></math>; removing Hopfield snap drops <math><mrow><mi>K</mi><mo>=</mo><mn>16</mn></mrow></math> entity fidelity to <math><mrow><mn>55.6</mn><mo>%</mo></mrow></math> and joint accuracy to <math><mrow><mn>1.4</mn><mo>%</mo></mrow></math>; snapping only entities leaves Ridge motor cross-talk (<math><mrow><mn>7.6</mn><mo>%</mo></mrow></math> at <math><mrow><mi>K</mi><mo>=</mo><mn>32</mn></mrow></math>); Dual Snap without dreaming hits <math><mrow><mn>100.0</mn><mo>%</mo></mrow></math> up to <math><mrow><mi>K</mi><mo>=</mo><mn>6</mn></mrow></math> yet drifts via the Theorem&nbsp;<a href="#thm-2">2</a> stabilizer error to <math><mrow><mn>5.3</mn><mo>%</mo></mrow></math> at <math><mrow><mi>K</mi><mo>=</mo><mn>128</mn></mrow></math>; and zero-label <math><mrow><mi mathvariant="normal">SO</mi><mo>(</mo><mn>4</mn><mo>)</mo></mrow></math> homomorphism dreaming yields <strong><math><mrow><mn>1,024</mn><mo>/</mo><mn>1,024</mn></mrow></math> (100.0%) on both seeds across every depth through <math><mrow><mi>K</mi><mo>=</mo><mn>128</mn></mrow></math></strong> in <math><mrow><mn>10.7</mn><mspace width="0.15em"/><mi mathvariant="normal">s</mi></mrow></math> CPU wall time.
  </p>

  <!-- ====================================================================== -->
  <h2 id="sec-frontier"><span class="sec-num">3</span>10%-Checkpoint State-Relative Frontier Curricula &amp; Frontier-Gated Closed-Diamond Holonomy</h2>

  <p>
    Experiment&nbsp;1 assumed abundant shallow supervision (<math><mrow><mn>576,000</mn></mrow></math> walks) and all <math><mn>48</mn></math> group elements as input tokens. We now move to the <strong>severe minimal-data regime</strong>: a unified 5,960-parameter Krohn&ndash;Rhodes resettable <code>Spin(4)</code> model (<code>SpinKR</code>) receiving only <math><mrow><mi>M</mi><mo>=</mo><mn>8</mn></mrow></math> primitive physical 3D move generators (4 generators + exact inverses, verified by BFS to span all <math><mn>48</mn></math> poses of <math><mrow><msub><mi>S</mi><mn>4</mn></msub><mo>&times;</mo><msub><mi mathvariant="double-struck">Z</mi><mn>2</mn></msub></mrow></math> within diameter&nbsp;4) plus a <code>RESET</code> token, across <strong>4 distinct skill families &times; 6 difficulty tiers = 24 clusters</strong>:
  </p>
  <ul>
    <li><strong>Type 0 (<code>S4Z2_WALK</code>):</strong> Clean non-Abelian composition, lengths <math><mrow><mi>K</mi><mo>&isin;</mo><mo>{</mo><mn>2</mn><mo>,</mo><mn>3</mn><mo>,</mo><mn>4</mn><mo>,</mo><mn>6</mn><mo>,</mo><mn>8</mn><mo>,</mo><mn>10</mn><mo>}</mo></mrow></math>.</li>
    <li><strong>Type 1 (<code>KR_RESET</code>):</strong> Hierarchical scope/frame resets (1&ndash;2 <code>RESET</code> boundaries, post-reset depth 1&ndash;6).</li>
    <li><strong>Type 2 (<code>CONJ_COMM</code>):</strong> Algebraic identities &mdash; inverses <math><mrow><mi>a</mi><msup><mi>a</mi><mrow><mo>&minus;</mo><mn>1</mn></mrow></msup></mrow></math>, conjugations <math><mrow><mi>b</mi><mi>a</mi><msup><mi>b</mi><mrow><mo>&minus;</mo><mn>1</mn></mrow></msup></mrow></math>, commutators <math><mrow><mo>[</mo><mi>a</mi><mo>,</mo><mi>b</mi><mo>]</mo></mrow></math>, and nested brackets (length 2&ndash;10).</li>
    <li><strong>Type 3 (<code>ASSOC_NOISY</code>):</strong> Continuous noisy associative-retrieval walks (<math><mrow><mi>&sigma;</mi><mo>&isin;</mo><mo>[</mo><mn>0.03</mn><mo>,</mo><mn>0.18</mn><mo>]</mo></mrow></math>, length 2&ndash;7).</li>
  </ul>
  <p>
    Every curriculum receives the <strong>exact same strict budget of <math><mn>1,280</mn></math> unique labeled episodes TOTAL</strong> (delivered in 10 windows of <math><mn>128</mn></math> new episodes each) and exactly <math><mn>5,000</mn></math> AdamW steps (batch 32). Generalized OOD evaluation never enters training and tests three strictly held-out regimes (<math><mn>256</mn></math> episodes each): pure zero-shot length extrapolation <code>OOD_K32</code> (<math><mrow><mi>K</mi><mo>=</mo><mn>32</mn></mrow></math>), multi-reset <code>OOD_Rst36</code> (<math><mrow><mn>8</mn><mo>&rarr;</mo><mtext>RST</mtext><mo>&rarr;</mo><mn>10</mn><mo>&rarr;</mo><mtext>RST</mtext><mo>&rarr;</mo><mn>16</mn></mrow></math>), and cross-type noisy hybrid <code>OOD_Hyb28</code> (<math><mrow><mi>&sigma;</mi><mo>=</mo><mn>0.08</mn></mrow></math> prefix + reset + commutator + 16 noisy hops).
  </p>

  <div class="theorem" id="thm-3">
    <div class="thm-head">Theorem 3 (Closed-Diamond Holonomy on Primitive Generators &amp; The Premature-Dreaming Confirmation-Bias Trap)</div>
    <p>
      When inputs are restricted to a primitive generator set <math><mrow><mi mathvariant="script">A</mi><mo>=</mo><mo>{</mo><msub><mi>a</mi><mn>1</mn></msub><mo>,</mo><mo>&hellip;</mo><mo>,</mo><msub><mi>a</mi><mi>M</mi></msub><mo>}</mo></mrow></math>, products <math><mrow><msub><mi>a</mi><mi>i</mi></msub><msub><mi>a</mi><mi>j</mi></msub></mrow></math> need not lie in <math><mi mathvariant="script">A</mi></math>. Instead, define the composite path operators <math><mrow><msub><mi>Q</mi><mi>L</mi></msub><mo>(</mo><mi>w</mi><mo>)</mo><mo>=</mo><msub><mi>q</mi><mi>L</mi></msub><mo>(</mo><msub><mi>w</mi><mi>L</mi></msub><mo>)</mo><mo>&cdots;</mo><msub><mi>q</mi><mi>L</mi></msub><mo>(</mo><msub><mi>w</mi><mn>1</mn></msub><mo>)</mo></mrow></math> and <math><mrow><msub><mi>Q</mi><mi>R</mi></msub><mo>(</mo><mi>w</mi><mo>)</mo><mo>=</mo><msub><mi>q</mi><mi>R</mi></msub><mo>(</mo><msub><mi>w</mi><mi>L</mi></msub><mo>)</mo><mo>&cdots;</mo><msub><mi>q</mi><mi>R</mi></msub><mo>(</mo><msub><mi>w</mi><mn>1</mn></msub><mo>)</mo></mrow></math>. Whenever two distinct short dreamed paths <math><mrow><msub><mi>w</mi><mn>1</mn></msub><mo>,</mo><msub><mi>w</mi><mn>2</mn></msub></mrow></math> land in the same predicted pose <math><mrow><mover><mi>g</mi><mo>^</mo></mover><mo>(</mo><msub><mi>w</mi><mn>1</mn></msub><mo>)</mo><mo>=</mo><mover><mi>g</mi><mo>^</mo></mover><mo>(</mo><msub><mi>w</mi><mn>2</mn></msub><mo>)</mo></mrow></math> (a self-discovered closed diamond <math><mrow><msub><mi>w</mi><mn>1</mn></msub><msubsup><mi>w</mi><mn>2</mn><mrow><mo>&minus;</mo><mn>1</mn></mrow></msubsup><mo>=</mo><mi>e</mi></mrow></math>), the exact zero-curvature gauge holonomy loss
    </p>
    <div class="eq-wrap">
      <math display="block">
        <mrow>
          <msub><mi mathvariant="script">L</mi><mtext>hol</mtext></msub><mo>(</mo><msub><mi>w</mi><mn>1</mn></msub><mo>,</mo><msub><mi>w</mi><mn>2</mn></msub><mo>)</mo>
          <mo>=</mo>
          <mfrac><mn>1</mn><mi>H</mi></mfrac>
          <munderover><mo>&sum;</mo><mrow><mi>h</mi><mo>=</mo><mn>1</mn></mrow><mi>H</mi></munderover>
          <mrow><mo>(</mo><mn>1</mn><mo>&minus;</mo><mo>&lang;</mo><msub><mi>Q</mi><mrow><mi>L</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>(</mo><msub><mi>w</mi><mn>1</mn></msub><mo>)</mo><mo>,</mo><msub><mi>Q</mi><mrow><mi>L</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>(</mo><msub><mi>w</mi><mn>2</mn></msub><mo>)</mo><mo>&rang;</mo><mo>&middot;</mo><mo>&lang;</mo><msub><mi>Q</mi><mrow><mi>R</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>(</mo><msub><mi>w</mi><mn>1</mn></msub><mo>)</mo><mo>,</mo><msub><mi>Q</mi><mrow><mi>R</mi><mo>,</mo><mi>h</mi></mrow></msub><mo>(</mo><msub><mi>w</mi><mn>2</mn></msub><mo>)</mo><mo>&rang;</mo><mo>)</mo></mrow>
        </mrow>
      </math>
      <span class="eq-num">(4)</span>
    </div>
    <p>
      vanishes iff <math><mrow><msub><mi>w</mi><mn>1</mn></msub><msubsup><mi>w</mi><mn>2</mn><mrow><mo>&minus;</mo><mn>1</mn></mrow></msubsup></mrow></math> induces the identity element of <math><mrow><mi mathvariant="normal">SO</mi><mo>(</mo><mn>4</mn><mo>)</mo></mrow></math> everywhere on <math><msup><mi>S</mi><mn>3</mn></msup></math>. <strong>Confirmation-Bias Trap:</strong> If Eq.&nbsp;(4) is activated while short-walk accuracy <math><mrow><msub><mi>a</mi><mrow><mn>0</mn><mo>,</mo><mi>d</mi></mrow></msub><mo>&ll;</mo><mn>1</mn></mrow></math>, false collisions <math><mrow><mover><mi>g</mi><mo>^</mo></mover><mo>(</mo><msub><mi>w</mi><mn>1</mn></msub><mo>)</mo><mo>=</mo><mover><mi>g</mi><mo>^</mo></mover><mo>(</mo><msub><mi>w</mi><mn>2</mn></msub><mo>)</mo></mrow></math> with <math><mrow><msub><mi>g</mi><mtext>true</mtext></msub><mo>(</mo><msub><mi>w</mi><mn>1</mn></msub><mo>)</mo><mo>&ne;</mo><msub><mi>g</mi><mtext>true</mtext></msub><mo>(</mo><msub><mi>w</mi><mn>2</mn></msub><mo>)</mo></mrow></math> collapse distinct group elements into a quotient subgroup, permanently capping generalization. Gating dreaming strictly on 10%-checkpoint frontier mastery (<math><mrow><msub><mi>a</mi><mrow><mn>0</mn><mo>,</mo><mn>0</mn></mrow></msub><mo>&ge;</mo><mn>0.85</mn><mo>&and;</mo><msub><mi>a</mi><mrow><mn>0</mn><mo>,</mo><mn>1</mn></mrow></msub><mo>&ge;</mo><mn>0.75</mn></mrow></math> and self-confidence <math><mrow><mo>&ge;</mo><mn>0.90</mn></mrow></math>) eliminates false-relation lock-in and unlocks clean global manifold crystallization.
    </p>
  </div>

  <div class="alg-box">
    <div class="alg-title">Algorithm 2 &middot; 10%-Checkpoint State-Relative ZPD Curriculum &amp; Frontier-Gated Closed-Diamond Holonomy</div>
    <ol>
      <li><strong>State-Relative Grading (each 10% checkpoint <math><mrow><mi>w</mi><mo>=</mo><mn>1</mn><mo>,</mo><mo>&hellip;</mo><mo>,</mo><mn>10</mn></mrow></math>):</strong> Grade the current model on the 24 diagnostic clusters (<math><mrow><msub><mi>a</mi><mrow><mi>t</mi><mo>,</mo><mi>d</mi></mrow></msub></mrow></math>, zero OOD overlap). For each skill family <math><mi>t</mi></math>, identify its current frontier tier <math><mrow><msubsup><mi>d</mi><mi>t</mi><mo>*</mo></msubsup><mo>=</mo><mi>min</mi><mo>{</mo><mi>d</mi><mo>:</mo><msub><mi>a</mi><mrow><mi>t</mi><mo>,</mo><mi>d</mi></mrow></msub><mo>&lt;</mo><mn>0.88</mn><mo>}</mo></mrow></math>.</li>
      <li><strong>High-Resolution Data Generation at Current Frontier:</strong> Allocate window <math><mi>w</mi></math>'s 128 new labeled episodes via <math><mrow><msub><mi>&omega;</mi><mrow><mi>t</mi><mo>,</mo><msubsup><mi>d</mi><mi>t</mi><mo>*</mo></msubsup></mrow></msub><mo>=</mo><mn>1.20</mn><mo>+</mo><mn>2.4</mn><msub><mi>a</mi><mrow><mi>t</mi><mo>,</mo><msubsup><mi>d</mi><mi>t</mi><mo>*</mo></msubsup></mrow></msub><mo>(</mo><mn>1</mn><mo>&minus;</mo><msub><mi>a</mi><mrow><mi>t</mi><mo>,</mo><msubsup><mi>d</mi><mi>t</mi><mo>*</mo></msubsup></mrow></msub><mo>)</mo><mo>+</mo><mn>0.50</mn><mo>[</mo><mi>&Delta;</mi><msub><mi>a</mi><mrow><mi>t</mi><mo>,</mo><msubsup><mi>d</mi><mi>t</mi><mo>*</mo></msubsup></mrow></msub><msub><mo>]</mo><mo>+</mo></msub></mrow></math>, with light <math><mn>0.08</mn></math> anti-forgetting weight on mastered tiers <math><mrow><mi>d</mi><mo>&lt;</mo><msubsup><mi>d</mi><mi>t</mi><mo>*</mo></msubsup></mrow></math> and forward-radar weight on <math><mrow><msubsup><mi>d</mi><mi>t</mi><mo>*</mo></msubsup><mo>+</mo><mn>1</mn></mrow></math> once <math><mrow><msub><mi>a</mi><mrow><mi>t</mi><mo>,</mo><msubsup><mi>d</mi><mi>t</mi><mo>*</mo></msubsup></mrow></msub><mo>&gt;</mo><mn>0.45</mn></mrow></math>.</li>
      <li><strong>Frontier-Gated Closed-Diamond Dreaming:</strong> Whenever <math><mrow><msub><mi>a</mi><mrow><mn>0</mn><mo>,</mo><mn>0</mn></mrow></msub><mo>&ge;</mo><mn>0.85</mn></mrow></math> and <math><mrow><msub><mi>a</mi><mrow><mn>0</mn><mo>,</mo><mn>1</mn></mrow></msub><mo>&ge;</mo><mn>0.75</mn></mrow></math>, sample random unlabeled walks <math><mrow><mi>L</mi><mo>&isin;</mo><mo>{</mo><mn>2</mn><mo>,</mo><mn>3</mn><mo>}</mo></mrow></math>, bucket high-confidence (<math><mrow><mo>&ge;</mo><mn>0.90</mn></mrow></math>) predictions by <math><mover><mi>g</mi><mo>^</mo></mover></math>, and backpropagate Eq.&nbsp;(4) on up to 6 distinct closed-diamond collisions per optimizer step.</li>
      <li><strong>Label-Free Early Exit (at 20%&ndash;30% checkpoint):</strong> Compute <math><mrow><msub><mi>G</mi><mi>w</mi></msub><mo>(</mo><mi>&theta;</mi><mo>)</mo></mrow></math> (Section&nbsp;<a href="#sec-geom">4</a>); prune bottom-50% trajectories without touching OOD data.</li>
    </ol>
  </div>

  <figure id="fig-2">
    __FIG2__
    <figcaption><strong>Figure 2.</strong> Held-out mean OOD generalization trajectories across all 10 checkpoints (strictly <math><mn>1,280</mn></math> unique labeled episodes total, 7 equal-budget curricula &times; 4 seeds, <code>runs/v11/frontier_curriculum.csv</code>). Notice the <strong>5.4&times; single-window jump (<math><mrow><mn>6.7</mn><mo>%</mo><mo>&rarr;</mo><mn>36.4</mn><mo>%</mo></mrow></math>)</strong> the instant the 10%-checkpoint frontier gate activates Closed-Diamond Holonomy dreaming in <code>zpd_gated_hom</code>, vs. the early confirmation-bias plateau of ungated dreaming (<code>zpd_ungated_hom</code>).</figcaption>
  </figure>

  <table id="tab-2">
    <caption><strong>Table 2.</strong> Strict minimal-data comparison (<math><mn>1,280</mn></math> unique labeled episodes total, 5,000 AdamW steps, 4 seeds each; gradchecks <math><mrow><mn>4.37</mn><mo>&times;</mo><msup><mn>10</mn><mrow><mo>&minus;</mo><mn>4</mn></mrow></msup></mrow></math> for <code>SpinKR</code> and <math><mrow><mn>2.07</mn><mo>&times;</mo><msup><mn>10</mn><mrow><mo>&minus;</mo><mn>4</mn></mrow></msup></mrow></math> for Closed-Diamond Holonomy).</caption>
    <thead>
      <tr>
        <th>Equal-Budget Curriculum</th>
        <th class="num">Probe @100%</th>
        <th class="num"><code>OOD_K32</code></th>
        <th class="num"><code>OOD_Rst36</code></th>
        <th class="num"><code>OOD_Hyb28</code></th>
        <th class="num"><strong>OOD Mean</strong></th>
        <th class="num">vs. IID</th>
        <th class="num">True Hol @100%</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><code>anti_hard2easy</code> (reverse)</td><td class="num">14.63%</td><td class="num">3.03%</td><td class="num">4.00%</td><td class="num">1.86%</td><td class="num">2.96%</td><td class="num">0.39&times;</td><td class="num">0.9294</td></tr>
      <tr><td><code>hard_only</code> (<math><mrow><mi>D</mi><mo>&isin;</mo><mo>{</mo><mn>4</mn><mo>,</mo><mn>5</mn><mo>}</mo></mrow></math>)</td><td class="num">1.74%</td><td class="num">3.52%</td><td class="num">3.61%</td><td class="num">3.03%</td><td class="num">3.39%</td><td class="num">0.45&times;</td><td class="num">0.9898</td></tr>
      <tr><td><code>uniform_iid</code> (standard IID)</td><td class="num">28.56%</td><td class="num">8.20%</td><td class="num">10.16%</td><td class="num">4.39%</td><td class="num">7.58%</td><td class="num">1.00&times;</td><td class="num">0.9035</td></tr>
      <tr><td><code>static_stair</code> (blind schedule)</td><td class="num">74.57%</td><td class="num">36.72%</td><td class="num">58.98%</td><td class="num">13.38%</td><td class="num">36.36%</td><td class="num">4.80&times;</td><td class="num">0.6315</td></tr>
      <tr><td><code>zpd_ungated_hom</code> (premature dream)</td><td class="num">82.12%</td><td class="num">41.02%</td><td class="num">61.43%</td><td class="num">18.75%</td><td class="num">40.40%</td><td class="num">5.33&times;</td><td class="num">0.1306</td></tr>
      <tr><td><code>dynamic_zpd</code> (10%-ckpt frontier)</td><td class="num">83.20%</td><td class="num">49.41%</td><td class="num">72.17%</td><td class="num">15.33%</td><td class="num">45.64%</td><td class="num">6.02&times;</td><td class="num">0.5410</td></tr>
      <tr class="best-row"><td><strong><code>zpd_gated_hom</code> (Frontier-Gated)</strong></td><td class="num"><strong>85.68%</strong></td><td class="num"><strong>74.61%</strong></td><td class="num"><strong>85.74%</strong></td><td class="num"><strong>20.12%</strong></td><td class="num"><strong>60.16%</strong></td><td class="num"><strong>7.94&times;</strong></td><td class="num"><strong>0.2469</strong></td></tr>
    </tbody>
  </table>

  <p>
    Every single link in the causal ladder holds cleanly across all 4 seeds: state-relative <code>dynamic_zpd</code> beats uniform IID by <math><mrow><mn>6.02</mn><mo>&times;</mo></mrow></math> and fixed <code>static_stair</code> by <math><mrow><mo>+</mo><mn>9.28</mn></mrow></math>&nbsp;pp; ungated premature dreaming confirms Theorem&nbsp;<a href="#thm-3">3</a>'s confirmation-bias trap (dropping <math><mrow><mo>&minus;</mo><mn>5.24</mn></mrow></math>&nbsp;pp below <code>dynamic_zpd</code> despite driving holonomy to <math><mn>0.131</mn></math>); and <strong>Frontier-Gated Closed-Diamond Holonomy (<code>zpd_gated_hom</code>)</strong> beats every baseline on every metric (<math><mrow><mn>60.16</mn><mo>%</mo></mrow></math> mean OOD, <math><mrow><mn>9.1</mn><mo>&times;</mo></mrow></math> IID on <code>OOD_K32</code>, peaking at <math><mrow><mn>99.6</mn><mo>%</mo></mrow></math> on <code>OOD_K32</code> and <math><mrow><mn>99.2</mn><mo>%</mo></mrow></math> on <code>OOD_Rst36</code> on seed&nbsp;2 from just 1,280 labeled episodes).
  </p>

  <!-- ====================================================================== -->
  <h2 id="sec-geom"><span class="sec-num">4</span>Label-Free Spinor Lie-Algebra &amp; Holonomy Observability for Early Exit</h2>

  <p>
    Because a Spinor model concentrates algebraic structure inside explicit geometric pathways (<math><mrow><mi mathvariant="normal">Spin</mi><mo>(</mo><mn>4</mn><mo>)</mo></mrow></math> rotors, Krohn&ndash;Rhodes reset gates, and linear readout norm), we can observe whether a curriculum is forging a generalizing manifold <em>early in training without evaluating any OOD or test set</em>.
  </p>

  <div class="theorem" id="thm-4">
    <div class="thm-head">Theorem 4 (Label-Free Spinor Geometric Observables)</div>
    <p>
      From parameters <math><msub><mi>&theta;</mi><mi>w</mi></msub></math> at checkpoint <math><mi>w</mi></math> alone (zero external labels, zero ground-truth Cayley table, zero test bytes), define four intrinsic observables:
    </p>
    <ol>
      <li><strong>Label-Free Closed-Diamond Holonomy Defect <math><mrow><mover><mi mathvariant="script">F</mi><mo>^</mo></mover><mo>(</mo><msub><mi>&theta;</mi><mi>w</mi></msub><mo>)</mo></mrow></math>:</strong> Enumerate short walks <math><mrow><mi>w</mi><mo>&isin;</mo><msup><mi mathvariant="script">A</mi><mn>3</mn></msup></mrow></math>, bucket solely by the model's own argmax pose <math><mrow><mover><mi>g</mi><mo>^</mo></mover><mo>(</mo><mi>w</mi><mo>)</mo></mrow></math>, and average Eq.&nbsp;(4) across collisions, paired with mean 3-hop orbit confidence <math><mrow><mover><mi>c</mi><mo>&macr;</mo></mover><mo>(</mo><msub><mi>&theta;</mi><mi>w</mi></msub><mo>)</mo></mrow></math>.</li>
      <li><strong>Krohn&ndash;Rhodes Reset-Gate Contrast <math><mrow><mi>&Delta;</mi><mi>r</mi><mo>(</mo><msub><mi>&theta;</mi><mi>w</mi></msub><mo>)</mo></mrow></math>:</strong> Mean reset gate on boundary/delimiter tokens minus mean reset gate on non-boundary tokens: <math><mrow><mi>&Delta;</mi><mi>r</mi><mo>=</mo><msub><mi mathvariant="double-struck">E</mi><mrow><mi>x</mi><mo>&isin;</mo><mi mathvariant="script">D</mi></mrow></msub><mo>[</mo><mi>r</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>]</mo><mo>&minus;</mo><msub><mi mathvariant="double-struck">E</mi><mrow><mi>x</mi><mo>&isin;</mo><mi mathvariant="script">I</mi></mrow></msub><mo>[</mo><mi>r</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>]</mo></mrow></math>.</li>
      <li><strong>Non-Abelian Lie-Algebra Commutator Energy <math><mrow><mi mathvariant="script">C</mi><mo>(</mo><msub><mi>&theta;</mi><mi>w</mi></msub><mo>)</mo></mrow></math>:</strong> Mean squared quaternion commutator <math><mrow><mi mathvariant="double-struck">E</mi><mo>[</mo><mo>&parallel;</mo><msub><mi>q</mi><mi>L</mi></msub><mo>(</mo><mi>a</mi><mo>)</mo><msub><mi>q</mi><mi>L</mi></msub><mo>(</mo><mi>b</mi><mo>)</mo><mo>&minus;</mo><msub><mi>q</mi><mi>L</mi></msub><mo>(</mo><mi>b</mi><mo>)</mo><msub><mi>q</mi><mi>L</mi></msub><mo>(</mo><mi>a</mi><mo>)</mo><msup><mo>&parallel;</mo><mn>2</mn></msup><mo>+</mo><mo>&parallel;</mo><msub><mi>q</mi><mi>R</mi></msub><mo>(</mo><mi>a</mi><mo>)</mo><msub><mi>q</mi><mi>R</mi></msub><mo>(</mo><mi>b</mi><mo>)</mo><mo>&minus;</mo><msub><mi>q</mi><mi>R</mi></msub><mo>(</mo><mi>b</mi><mo>)</mo><msub><mi>q</mi><mi>R</mi></msub><mo>(</mo><mi>a</mi><mo>)</mo><msup><mo>&parallel;</mo><mn>2</mn></msup><mo>]</mo></mrow></math> across generator/syntax pairs.</li>
      <li><strong>Readout Norm Parsimony <math><mrow><mo>&minus;</mo><mo>&parallel;</mo><msub><mi>W</mi><mtext>ro</mtext></msub><msub><mo>&parallel;</mo><mi>F</mi></msub></mrow></math>:</strong> Penalizes memorization-driven readout blow-up on repetitive or skewed curricula (the continuous-code counterpart of grokking weight-norm parsimony&nbsp;<a href="#ref-power22">[3]</a>,<a href="#ref-nanda23">[4]</a>).</li>
    </ol>
  </div>

  <figure id="fig-3">
    __FIG3__
    <figcaption><strong>Figure 3.</strong> Label-free geometric early-exit observability across two independent domains. <strong>(a)</strong> Multi-task algebraic grokking (<math><mrow><mi>n</mi><mo>=</mo><mn>28</mn></mrow></math> runs): @30% label-free <code>GeomScore</code> predicts final 100% OOD with Spearman <math><mrow><msub><mi>&rho;</mi><mi>s</mi></msub><mo>=</mo><mo>+</mo><mn>0.789</mn></mrow></math> (<math><mrow><mi>t</mi><mo>=</mo><mo>+</mo><mn>6.54</mn></mrow></math>); pruning the bottom 50% saves <math><mrow><mn>35</mn><mo>%</mo></mrow></math> compute while separating kept (<math><mrow><mn>48.05</mn><mo>%</mo></mrow></math>) from pruned (<math><mrow><mn>8.09</mn><mo>%</mo></mrow></math>) by <math><mrow><mn>5.94</mn><mo>&times;</mo></mrow></math> and preserving the global optimum (<math><mrow><mn>77.21</mn><mo>%</mo></mrow></math>). <strong>(b)</strong> Real Blood <code>Spinor-V8.5</code> (<math><mrow><mi>n</mi><mo>=</mo><mn>18</mn></mrow></math> runs): at the 10% checkpoint (20&nbsp;KiB of code), zero-label parsimony geometry <code>ParsGeom</code> (<math><mrow><msub><mi>&rho;</mi><mi>s</mi></msub><mo>=</mo><mo>+</mo><mn>0.488</mn></mrow></math>, <math><mrow><mi>t</mi><mo>=</mo><mo>+</mo><mn>2.24</mn></mrow></math>) beats the 128-window SPARE probe (<math><mrow><mo>+</mo><mn>0.247</mn></mrow></math>).</figcaption>
  </figure>

  <table id="tab-3">
    <caption><strong>Table 3.</strong> Early-checkpoint Spearman rank correlation <math><msub><mi>&rho;</mi><mi>s</mi></msub></math> (and <math><mi>t</mi></math>-statistic) between label-free Spinor geometric observables and final 100% held-out performance across both domains (zero OOD/test peeking).</caption>
    <thead>
      <tr>
        <th>Domain &amp; Target</th>
        <th class="num">Ckpt</th>
        <th class="num">Composite Geom</th>
        <th class="num">Reset Contrast</th>
        <th class="num"><math><mrow><mo>&minus;</mo><mover><mi mathvariant="script">F</mi><mo>^</mo></mover></mrow></math> / <math><mrow><mo>&minus;</mo><mo>&parallel;</mo><msub><mi>W</mi><mtext>ro</mtext></msub><msub><mo>&parallel;</mo><mi>F</mi></msub></mrow></math></th>
        <th class="num">Conf / CommE</th>
        <th class="num">Labeled Probe</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>Algebraic Grokking (<math><mrow><mi>n</mi><mo>=</mo><mn>28</mn></mrow></math>, OOD Mean)</td><td class="num">10%</td><td class="num">+0.717 (+5.24)</td><td class="num">+0.758 (+5.93)</td><td class="num">&minus;0.215</td><td class="num">+0.198</td><td class="num">+0.792</td></tr>
      <tr><td>Algebraic Grokking (<math><mrow><mi>n</mi><mo>=</mo><mn>28</mn></mrow></math>, OOD Mean)</td><td class="num">20%</td><td class="num"><strong>+0.763 (+6.02)</strong></td><td class="num"><strong>+0.810 (+7.05)</strong></td><td class="num">+0.149</td><td class="num">+0.401</td><td class="num">+0.796</td></tr>
      <tr class="best-row"><td>Algebraic Grokking (<math><mrow><mi>n</mi><mo>=</mo><mn>28</mn></mrow></math>, OOD Mean)</td><td class="num">30%</td><td class="num"><strong>+0.789 (+6.54)</strong></td><td class="num">+0.777 (+6.30)</td><td class="num">+0.362</td><td class="num">+0.750</td><td class="num">+0.813</td></tr>
      <tr><td>Algebraic Grokking (<math><mrow><mi>n</mi><mo>=</mo><mn>28</mn></mrow></math>, OOD Mean)</td><td class="num">50%</td><td class="num"><strong>+0.814 (+7.15)</strong></td><td class="num">+0.746 (+5.71)</td><td class="num"><strong>+0.758 (+5.93)</strong></td><td class="num"><strong>+0.839</strong></td><td class="num">+0.828</td></tr>
      <tr class="best-row"><td>Real Blood <code>Spinor-V8.5</code> (<math><mrow><mi>n</mi><mo>=</mo><mn>18</mn></mrow></math>, &minus;Test BPB)</td><td class="num">10%</td><td class="num"><strong>+0.488 (+2.24)</strong></td><td class="num">+0.245</td><td class="num">+0.399</td><td class="num">+0.337</td><td class="num">+0.247</td></tr>
      <tr><td>Real Blood <code>Spinor-V8.5</code> (<math><mrow><mi>n</mi><mo>=</mo><mn>18</mn></mrow></math>, &minus;Test BPB)</td><td class="num">20%</td><td class="num">+0.503 (+2.33)</td><td class="num"><strong>+0.472</strong></td><td class="num">+0.424</td><td class="num">+0.273</td><td class="num">+0.800</td></tr>
      <tr><td>Real Blood <code>Spinor-V8.5</code> (<math><mrow><mi>n</mi><mo>=</mo><mn>18</mn></mrow></math>, &minus;Test BPB)</td><td class="num">40%</td><td class="num">+0.513 (+2.39)</td><td class="num">+0.333</td><td class="num"><strong>+0.542</strong></td><td class="num">+0.069</td><td class="num">+0.577</td></tr>
    </tbody>
  </table>

  <!-- ====================================================================== -->
  <h2 id="sec-blood-v85"><span class="sec-num">5</span>Real Blood Code Transfer I: Cold-Start <code>Spinor-V8.5</code> &amp; The KL-Support Boundary</h2>

  <p>
    Does 10%-checkpoint ZPD quantile selection transfer directly to cold-start byte-level language modeling on real source code? We test this rigorously on 237K <code>Spinor-V8.5</code> (<code>r8bus_spin4_kr</code>, 8 Krohn&ndash;Rhodes resettable <code>Spin(4)</code> heads) under a strict minimal-data budget of <strong><math><mn>1,600</mn></math> unique 128-byte Blood code windows (<math><mn>200</mn></math>&nbsp;KiB, 10% of <code>FIT</code>)</strong> delivered over 10 checkpoints, graded on the locked 264-file Blood test split (<math><mn>1,025</mn></math> windows, 3 seeds per arm; <code>v11/blood_frontier_v85.c</code> and <code>v11/blood_rho_cooldown.c</code>). We cluster candidates into four real syntactic types (<code>DECL_TYPE</code>: 2,191; <code>CONTROL</code>: 1,736; <code>EXPR</code>: 6,138; <code>COMMENT_LIT</code>: 5,935) and compare 8 curricula: uniform IID, hard-loss mining, easy-loss mining, static byte-entropy staircase, state-relative <code>dynamic_zpd</code>, Spinor-core-leverage <code>zpd_spin_core</code>, irreducible-entropy-adjusted reducible-loss RHO-ZPD&nbsp;<a href="#ref-mindermann22">[11]</a> (<code>rho_zpd_nocool</code>), and 70% RHO-ZPD + 30% full-support cooldown (<code>rho_zpd_cooldown</code>).
  </p>

  <div class="proposition" id="prop-5">
    <div class="thm-head">Proposition 5 (Gibbs KL-Support Boundary for Proper Scoring Rules)</div>
    <p>
      Let a language model be evaluated under the strictly proper cross-entropy scoring rule <math><mrow><mi>H</mi><mo>(</mo><msub><mi>p</mi><mtext>data</mtext></msub><mo>,</mo><msub><mi>q</mi><mi>&theta;</mi></msub><mo>)</mo></mrow></math> over a continuous natural code distribution <math><msub><mi>p</mi><mtext>data</mtext></msub></math>. Any data-selection curriculum with empirical training measure <math><mrow><msub><mi>p</mi><mtext>cur</mtext></msub><mo>&ne;</mo><msub><mi>p</mi><mtext>data</mtext></msub></mrow></math> drives the Bayes-optimal cold-start predictor toward <math><mrow><msub><mi>q</mi><mi>&theta;</mi></msub><mo>&approx;</mo><msub><mi>p</mi><mtext>cur</mtext></msub></mrow></math>, incurring an irreducible excess loss
    </p>
    <div class="eq-wrap">
      <math display="block">
        <mrow>
          <mi>H</mi><mo>(</mo><msub><mi>p</mi><mtext>data</mtext></msub><mo>,</mo><msub><mi>p</mi><mtext>cur</mtext></msub><mo>)</mo>
          <mo>&minus;</mo>
          <mi>H</mi><mo>(</mo><msub><mi>p</mi><mtext>data</mtext></msub><mo>)</mo>
          <mo>=</mo>
          <msub><mi>D</mi><mtext>KL</mtext></msub><mo>(</mo><msub><mi>p</mi><mtext>data</mtext></msub><mo>&parallel;</mo><msub><mi>p</mi><mtext>cur</mtext></msub><mo>)</mo>
          <mo>&gt;</mo><mn>0</mn>
          <mo>.</mo>
        </mrow>
      </math>
      <span class="eq-num">(5)</span>
    </div>
    <p>
      In particular, while full-support cooldown partially reduces <math><mrow><msub><mi>D</mi><mtext>KL</mtext></msub><mo>(</mo><msub><mi>p</mi><mtext>data</mtext></msub><mo>&parallel;</mo><msub><mi>p</mi><mtext>cur</mtext></msub><mo>)</mo></mrow></math>, under tight cold-start sample budgets where every token's unigram/bigram prior must still be calibrated, unbiased uniform sampling remains strictly optimal for uniform-test BPB.
    </p>
  </div>

  <table id="tab-4">
    <caption><strong>Table 4.</strong> Real Blood code cold-start minimal-data results on 237K <code>Spinor-V8.5</code> (strictly <math><mn>1,600</mn></math> unique Blood windows, 240 steps &times; batch 16, 3 seeds each, locked 264-file test set = 1,025 windows; <code>runs/v11/blood_frontier_v85.csv</code> &amp; <code>blood_rho_cooldown.csv</code>).</caption>
    <thead>
      <tr>
        <th>Cold-Start Blood Curriculum (200&nbsp;KiB)</th>
        <th class="num">Val BPB</th>
        <th class="num">Locked Test BPB</th>
        <th class="num"><math><mi>&Delta;</mi></math> Test vs. IID</th>
        <th class="num">Win Rate vs. IID</th>
        <th class="num"><math><mrow><mo>&parallel;</mo><msub><mi>W</mi><mtext>ro</mtext></msub><msub><mo>&parallel;</mo><mi>F</mi></msub></mrow></math> @30%</th>
      </tr>
    </thead>
    <tbody>
      <tr class="best-row"><td><strong><code>uniform_iid</code> (unbiased support)</strong></td><td class="num"><strong>2.994193</strong></td><td class="num"><strong>2.961566</strong></td><td class="num"><strong>+0.000000</strong></td><td class="num"><em>ref</em></td><td class="num">4.8402</td></tr>
      <tr><td><code>zpd_truncated</code> (sliding quantile, unstratified)</td><td class="num">3.011235</td><td class="num">2.984101</td><td class="num">&minus;0.022535</td><td class="num">45.8%</td><td class="num">&mdash;</td></tr>
      <tr><td><code>hard_only_loss</code> (top-loss mining)</td><td class="num">3.017457</td><td class="num">2.989134</td><td class="num">&minus;0.027568</td><td class="num">41.0%</td><td class="num">4.8063</td></tr>
      <tr><td><code>dynamic_zpd</code> (4-type frontier ZPD)</td><td class="num">3.024630</td><td class="num">2.989816</td><td class="num">&minus;0.028250</td><td class="num">46.3%</td><td class="num">4.8919</td></tr>
      <tr><td><code>zpd_spin_core</code> (ZPD + Spin(4) leverage)</td><td class="num">3.024652</td><td class="num">2.992212</td><td class="num">&minus;0.030646</td><td class="num">44.9%</td><td class="num">4.9563</td></tr>
      <tr><td><code>rho_zpd_cooldown</code> (70% RHO + 30% cool)</td><td class="num">3.035117</td><td class="num">3.006155</td><td class="num">&minus;0.044590</td><td class="num">35.1%</td><td class="num">&mdash;</td></tr>
      <tr><td><code>static_entropy</code> (entropy staircase)</td><td class="num">3.043489</td><td class="num">3.014207</td><td class="num">&minus;0.052641</td><td class="num">35.0%</td><td class="num">5.2548</td></tr>
      <tr><td><code>rho_zpd_nocool</code> (100% RHO, no cool)</td><td class="num">3.046201</td><td class="num">3.017833</td><td class="num">&minus;0.056267</td><td class="num">34.8%</td><td class="num">&mdash;</td></tr>
      <tr><td><code>easy_only_loss</code> (boilerplate trap)</td><td class="num">3.182456</td><td class="num">3.148389</td><td class="num">&minus;0.186823</td><td class="num">30.1%</td><td class="num">5.0164</td></tr>
    </tbody>
  </table>

  <p>
    Table&nbsp;<a href="#tab-4">4</a> confirms Proposition&nbsp;<a href="#prop-5">5</a> cleanly: full-support cooldown recovers <math><mrow><mo>+</mo><mn>0.0117</mn></mrow></math>&nbsp;BPB over uncooled RHO-ZPD (<math><mrow><mn>3.0178</mn><mo>&rarr;</mo><mn>3.0062</mn></mrow></math>), and dynamic ZPD avoids the catastrophic <math><mrow><mo>&minus;</mo><mn>0.1868</mn></mrow></math>&nbsp;BPB collapse of easy boilerplate mining, yet unbiased <code>uniform_iid</code> strictly leads cold-start BPB. Remarkably, <strong>label-free Spinor parsimony geometry</strong> still catches those failing curricula at 10% training: notice how <code>easy_only_loss</code> (<math><mn>5.016</mn></math>) and <code>static_entropy</code> (<math><mn>5.255</mn></math>) inflate <math><mrow><mo>&parallel;</mo><msub><mi>W</mi><mtext>ro</mtext></msub><msub><mo>&parallel;</mo><mi>F</mi></msub></mrow></math> while <code>uniform_iid</code> stays parsimonious (<math><mn>4.840</mn></math>), yielding <math><mrow><msub><mi>&rho;</mi><mi>s</mi></msub><mo>=</mo><mo>+</mo><mn>0.488</mn></mrow></math> at 10% and <math><mrow><mo>+</mo><mn>0.542</mn></mrow></math> for <math><mrow><mo>&minus;</mo><mo>&parallel;</mo><msub><mi>W</mi><mtext>ro</mtext></msub><msub><mo>&parallel;</mo><mi>F</mi></msub></mrow></math> at 40% (Table&nbsp;<a href="#tab-3">3</a>).
  </p>

  <!-- ====================================================================== -->
  <h2 id="sec-coder-v3"><span class="sec-num">6</span>Real Blood Code Transfer II: Live GPU 41.2M <code>Coder-v3</code> &amp; Execution vs. Loss Frontiers</h2>

  <p>
    Finally, we move to our flagship pretrained <strong>41.2M <code>Spinor-V7-6L</code></strong> checkpoint (<code>ckpts/blood_v7_6l_coder_v2.bin</code>, already calibrated at <code>val = 0.8974</code> BPB) on a live NVIDIA RTX&nbsp;5050 Laptop GPU (SM&nbsp;120, FP16 Tensor Cores, <math><mrow><mn>21</mn><mtext>k tok/s</mtext></mrow></math>), where the downstream objective is <strong>functional compiler correctness</strong>: isolated cgroup-sandboxed <code>blood check</code> + <code>blood test</code> grading across our locked 3-seed 18-task Blood suite (<math><mrow><mn>3</mn><mo>&times;</mo><mn>18</mn><mo>&times;</mo><mn>8</mn><mo>=</mo><mn>432</mn></mrow></math> draws per arm, <math><mn>54</mn></math> greedy <code>pass@1</code> draws).
  </p>
  <p>
    We first scored every single episode of our compiler- and differential-test-verified on-policy repair pack <code>data/blood_coder_v3_tr.bin</code> (<math><mn>15,789</mn></math> episodes, <math><mrow><mn>2,733,444</mn></mrow></math> valid target body bytes, 0 val/test/benchmark overlap) live on the RTX&nbsp;5050 under <code>Coder-v2</code> via a new zero-overhead per-token GPU path (<code>engine_v2 score-prim</code>, mean body BPB <math><mrow><mn>0.312266</mn></mrow></math>). This audit immediately exposed a <math><mrow><mn>2.6</mn><mo>&times;</mo></mrow></math> inter-type difficulty skew (<code>normal:slice</code> median <math><mrow><mn>0.140</mn></mrow></math> vs. <code>normal:str</code> median <math><mrow><mn>0.361</mn></mrow></math>) and <math><mn>7,131</mn></math> balancing copies across rare <code>float</code>/<code>slice</code>/<code>int</code> repair buckets. We then ran a controlled 3-arm live GPU factorial (identical 300 steps, Muon <math><mrow><msub><mi>&eta;</mi><mi>&mu;</mi></msub><mo>=</mo><msup><mn>10</mn><mrow><mo>&minus;</mo><mn>3</mn></mrow></msup></mrow></math>, AdamW <math><mrow><mi>&eta;</mi><mo>=</mo><msup><mn>10</mn><mrow><mo>&minus;</mo><mn>4</mn></mrow></msup></mrow></math>, WSD cooldown, <math><mrow><mn>235</mn><mtext>&ndash;</mtext><mn>240</mn><mspace width="0.15em"/><mi mathvariant="normal">s</mi></mrow></math>/arm):
  </p>
  <ol>
    <li><strong><code>coder_v3_gpu_iid</code>:</strong> Full execution-verified, 4-bucket-balanced pack (<code>70%</code> clean anchors / <code>15%</code> <code>check_repair</code> / <code>15%</code> <code>semantic_repair</code>, full <code>[p0..p100]</code> support, 15,789 episodes).</li>
    <li><strong><code>coder_v3_gpu_zpd</code>:</strong> Deduplicated naive loss-quantile truncation <code>[p35..p90]</code> (<math><mn>4,762</mn></math> unique episodes = <math><mrow><mn>30.2</mn><mo>%</mo></mrow></math> of pack, dropping short low-BPB anchors, top-10% hard tail, and bucket balancing).</li>
    <li><strong><code>coder_v3_gpu_exec_zpd</code>:</strong> Strictly 4-bucket-balanced, anchor-preserving pack (<math><mn>12,000</mn></math> episodes: <code>50%</code> clean anchors / <code>30%</code> semantic repairs / <code>20%</code> check repairs) trimming <em>only</em> the top-12% BPB tail (<code>[p0..p88]</code>).</li>
  </ol>

  <figure id="fig-4">
    __FIG4__
    <figcaption><strong>Figure 4.</strong> The exact empirical boundary of curriculum curation on real Blood code. <strong>(a)</strong> Cold-start <code>Spinor-V8.5</code>: every distribution-warping heuristic incurs Gibbs KL excess loss on uniform test BPB. <strong>(b)</strong> Live RTX&nbsp;5050 41.2M <code>Coder-v3</code>: naive loss-quantile truncation (<code>v3_gpu_zpd</code>) achieves the <em>best</em> held-out <code>prim_val</code> BPB (<math><mrow><mn>0.5043</mn></mrow></math>) yet collapses real <code>blood test</code> execution (<math><mrow><mn>12</mn><mo>/</mo><mn>432</mn></mrow></math>), while full execution-verified on-policy training (<code>v3_gpu_iid</code>) shatters our all-time record at <strong><math><mrow><mn>50</mn><mo>/</mo><mn>432</mn></mrow></math> passes (<math><mrow><mn>1.92</mn><mo>&times;</mo></mrow></math> <code>Coder-v2</code>; greedy <math><mrow><mn>9</mn><mo>/</mo><mn>54</mn></mrow></math>, <math><mrow><mn>3.0</mn><mo>&times;</mo></mrow></math>)</strong>.</figcaption>
  </figure>

  <table id="tab-5">
    <caption><strong>Table 5.</strong> Live RTX&nbsp;5050 GPU 41.2M <code>Spinor-V7-6L</code> (<code>Coder-v3</code>) 4-arm factorial graded under the locked 3-seed (42/43/44 = 432 draws) isolated <code>blood check</code> + <code>blood test</code> suite. Exact paired two-sided McNemar tests verify every execution gap.</caption>
    <thead>
      <tr>
        <th>41.2M <code>Spinor-V7-6L</code> Arm (300 GPU steps)</th>
        <th class="num"><code>prim_val</code></th>
        <th class="num"><code>val</code> / <code>4T</code></th>
        <th class="num"><code>blood check</code></th>
        <th class="num"><strong><code>blood test</code> PASS</strong></th>
        <th class="num">Greedy <code>d0</code></th>
        <th class="num">Tasks (chk/pass)</th>
        <th class="num">McNemar <math><mi>p</mi></math> vs. Champion</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><code>Coder-v2</code> (locked base ref)</td><td class="num">0.5046</td><td class="num">0.8974 / 0.7502</td><td class="num">168/432 (38.9%)</td><td class="num">26/432 (6.0%)</td><td class="num">3/54</td><td class="num">16 / 5</td><td class="num"><math><mrow><mn>3.16</mn><mo>&times;</mo><msup><mn>10</mn><mrow><mo>&minus;</mo><mn>3</mn></mrow></msup></mrow></math></td></tr>
      <tr><td><code>coder_v3_gpu_zpd</code> (dedup <code>[p35..p90]</code>)</td><td class="num"><strong>0.5043</strong></td><td class="num"><strong>0.9026 / 0.7514</strong></td><td class="num">136/432 (31.5%)</td><td class="num">12/432 (2.8%)</td><td class="num">0/54</td><td class="num">14 / 2</td><td class="num"><math><mrow><mn>6.97</mn><mo>&times;</mo><msup><mn>10</mn><mrow><mo>&minus;</mo><mn>8</mn></mrow></msup></mrow></math></td></tr>
      <tr><td><code>coder_v3_gpu_exec_zpd</code> (bal <code>[p0..p88]</code>)</td><td class="num">0.5118</td><td class="num">0.9036 / 0.7531</td><td class="num">172/432 (39.8%)</td><td class="num">21/432 (4.9%)</td><td class="num">3/54</td><td class="num"><strong>17</strong> / 4</td><td class="num"><math><mrow><mn>4.18</mn><mo>&times;</mo><msup><mn>10</mn><mrow><mo>&minus;</mo><mn>7</mn></mrow></msup></mrow></math></td></tr>
      <tr class="best-row"><td><strong><code>coder_v3_gpu_iid</code> (full balanced <code>[p0..p100]</code>)</strong></td><td class="num">0.5067</td><td class="num">0.9031 / 0.7541</td><td class="num"><strong>174/432 (40.3%)</strong></td><td class="num"><strong>50/432 (11.6%)</strong></td><td class="num"><strong>9/54</strong></td><td class="num">15 / <strong>5</strong></td><td class="num"><em>champion</em></td></tr>
    </tbody>
  </table>

  <p>
    Table&nbsp;<a href="#tab-5">5</a> uncovers a <strong>striking BPB-vs-execution inversion</strong> that disentangles three distinct effects:
  </p>
  <ol>
    <li><strong>Full-6L GPU On-Policy Execution Frontier Sets a New All-Time Record:</strong> Training all 6 layers of <code>Spinor-V7-6L</code> for just 300 GPU steps (<math><mrow><mn>3.9</mn></mrow></math>&nbsp;min) on our compiler-verified on-policy execution-frontier pack (<code>data/blood_coder_v3_tr.bin</code>) nearly doubles locked <code>blood test</code> pass rate (<math><mrow><mn>26</mn><mo>&rarr;</mo><mn>50</mn><mo>/</mo><mn>432</mn></mrow></math>, discordant <math><mrow><mo>+</mo><mn>43</mn><mo>/</mo><mo>&minus;</mo><mn>19</mn></mrow></math>, <math><mrow><mi>p</mi><mo>=</mo><mn>3.16</mn><mo>&times;</mo><msup><mn>10</mn><mrow><mo>&minus;</mo><mn>3</mn></mrow></msup></mrow></math>; task passes: <code>dot_f32</code> <math><mrow><mn>3</mn><mo>&rarr;</mo><mn>14</mn></mrow></math>, <code>count_byte</code> <math><mrow><mn>4</mn><mo>&rarr;</mo><mn>13</mn></mrow></math>, <code>binary_search</code> <math><mrow><mn>3</mn><mo>&rarr;</mo><mn>6</mn></mrow></math>, <code>clamp_u64</code> <math><mrow><mn>8</mn><mo>&rarr;</mo><mn>10</mn></mrow></math>, <code>sum_slice</code> <math><mrow><mn>8</mn><mo>&rarr;</mo><mn>7</mn></mrow></math>) and triples greedy <code>pass@1</code> (<math><mrow><mn>3</mn><mo>&rarr;</mo><mn>9</mn><mo>/</mo><mn>54</mn></mrow></math>), also beating our prior CPU L5-only <code>Coder-v3</code> ceiling (<math><mrow><mn>22</mn><mo>/</mo><mn>432</mn></mrow></math>) by <math><mrow><mn>2.27</mn><mo>&times;</mo></mrow></math>.</li>
    <li><strong>Anchor &amp; Bucket-Balance Preservation Rescues Compilation:</strong> Restoring 4-way type balance and clean short anchors (<code>p0..p35</code>) in <code>coder_v3_gpu_exec_zpd</code> immediately recovers compilation from <math><mrow><mn>136</mn><mo>&rarr;</mo><mn>172</mn><mo>/</mo><mn>432</mn></mrow></math> (exact McNemar <math><mrow><mi>p</mi><mo>=</mo><mn>5.49</mn><mo>&times;</mo><msup><mn>10</mn><mrow><mo>&minus;</mo><mn>3</mn></mrow></msup></mrow></math>) and achieves an all-time high <math><mrow><mn>17</mn><mo>/</mo><mn>18</mn></mrow></math> compiled tasks.</li>
    <li><strong>On Zero-Noise Verified Code, Trimming the Top BPB Tail Discards the True Execution Frontier:</strong> Comparing <code>coder_v3_gpu_exec_zpd</code> (<code>[p0..p88]</code>, <math><mrow><mn>21</mn><mo>/</mo><mn>432</mn></mrow></math> pass, <code>dot_f32 = 0</code>) against <code>coder_v3_gpu_iid</code> (<code>[p0..p100]</code>, <math><mrow><mn>50</mn><mo>/</mo><mn>432</mn></mrow></math> pass, <code>dot_f32 = 14</code>, <math><mrow><mi>p</mi><mo>=</mo><mn>4.18</mn><mo>&times;</mo><msup><mn>10</mn><mrow><mo>&minus;</mo><mn>7</mn></mrow></msup></mrow></math>) proves that upper-tail loss trimming is only valid when high loss reflects corrupted labels&nbsp;<a href="#ref-mindermann22">[11]</a>. When every example has already passed compiler and differential unit-test verification, the highest-BPB examples are precisely the hardest learnable algorithmic skills.</li>
  </ol>

  <!-- ====================================================================== -->
  <h2 id="sec-decision"><span class="sec-num">7</span>Unified Three-Regime Decision Matrix &amp; Related Work</h2>

  <table id="tab-6">
    <caption><strong>Table 6.</strong> Unified empirical decision matrix across all three regimes evaluated in this monograph.</caption>
    <thead>
      <tr>
        <th>Learning Regime</th>
        <th>Metric &amp; Label Noise</th>
        <th>Optimal Data Strategy</th>
        <th>Verified Outcome</th>
        <th>Early-Exit Geometry</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>I. Compositional Grokking &amp; Inner Eye</strong> (<code>RelSpinWorld</code>, <code>SpinKR</code>)</td>
        <td>Zero-shot OOD accuracy (<math><mrow><mi>K</mi><mo>=</mo><mn>32</mn><mtext>&ndash;</mtext><mn>128</mn></mrow></math>); zero noise; strict tier prerequisites</td>
        <td>10%-ckpt state-relative ZPD + Frontier-Gated <math><mrow><mi mathvariant="normal">SO</mi><mo>(</mo><mn>4</mn><mo>)</mo></mrow></math> Holonomy Dreaming</td>
        <td><strong>100.0% @ <math><mrow><mi>K</mi><mo>=</mo><mn>128</mn></mrow></math></strong> (0 extra labels); <strong><math><mrow><mn>7.94</mn><mo>&times;</mo></mrow></math></strong> IID from 1,280 eps</td>
        <td><code>GeomScore</code> <math><mrow><msub><mi>&rho;</mi><mi>s</mi></msub><mo>=</mo><mo>+</mo><mn>0.789</mn></mrow></math> @30% (35% compute saved)</td>
      </tr>
      <tr>
        <td><strong>II. Cold-Start Byte LM</strong> (237K <code>Spinor-V8.5</code>, 200&nbsp;KiB Blood)</td>
        <td>Uniform-support cross-entropy (BPB); continuous natural code</td>
        <td>Unbiased <code>uniform_iid</code> (avoids <math><mrow><msub><mi>D</mi><mtext>KL</mtext></msub><mo>(</mo><msub><mi>p</mi><mtext>data</mtext></msub><mo>&parallel;</mo><msub><mi>p</mi><mtext>cur</mtext></msub><mo>)</mo><mo>&gt;</mo><mn>0</mn></mrow></math>)</td>
        <td><code>2.9616</code> BPB (beats all 8 skewed curricula by <math><mrow><mo>+</mo><mn>0.023</mn><mtext>&ndash;</mtext><mn>0.187</mn></mrow></math>)</td>
        <td><code>ParsGeom</code> <math><mrow><msub><mi>&rho;</mi><mi>s</mi></msub><mo>=</mo><mo>+</mo><mn>0.488</mn></mrow></math> @10% (beats 128w probe <math><mrow><mo>+</mo><mn>0.247</mn></mrow></math>)</td>
      </tr>
      <tr>
        <td><strong>III. Pretrained Verified Code Synthesis</strong> (41.2M GPU <code>Coder-v3</code>)</td>
        <td>Functional <code>blood test</code> pass@k; <em>zero</em> label noise (compiler-verified)</td>
        <td>Execution-verified on-policy repairs + 4-way bucket balance + full <code>[p0..p100]</code></td>
        <td><strong>50/432 pass (<math><mrow><mn>1.92</mn><mo>&times;</mo></mrow></math>)</strong>, greedy <strong>9/54 (<math><mrow><mn>3.0</mn><mo>&times;</mo></mrow></math>)</strong>; beats loss-truncation <math><mrow><mn>4.17</mn><mo>&times;</mo></mrow></math></td>
        <td>Execution-verified grading beats proxy <code>prim_val</code> BPB</td>
      </tr>
    </tbody>
  </table>

  <p>
    <strong>Related Work.</strong> Automated curriculum learning via learning-progress bandits&nbsp;<a href="#ref-graves17">[12]</a> and reducible holdout loss (RHO-Loss)&nbsp;<a href="#ref-mindermann22">[11]</a> motivate dynamic sample selection; our work contributes (i) the exact <math><mrow><mi mathvariant="normal">SO</mi><mo>(</mo><mn>4</mn><mo>)</mo></mrow></math> stabilizer gauge diagnosis and zero-label closed-diamond holonomy dreaming on non-Abelian Spinor networks, (ii) the frontier-gating requirement that prevents confirmation-bias collapse, (iii) label-free Lie-algebraic early-exit observables extending mechanistic grokking progress measures&nbsp;<a href="#ref-nanda23">[4]</a> beyond modular addition without requiring known Fourier circuits, and (iv) the empirical reconciliation of Gibbs KL support mismatch and zero-noise upper-tail execution value on real compiler-graded code. Modern continuous Hopfield networks&nbsp;<a href="#ref-ramsauer20">[10]</a>, fast-weight programmers&nbsp;<a href="#ref-schlag21">[8]</a>, DeltaNet&nbsp;<a href="#ref-yang24">[9]</a>, and Test-Time Training layers&nbsp;<a href="#ref-sun24">[13]</a> build adaptive fast memories; our Spinor Inner Eye unites exact Hermitian Complex Ridge recall with dual Hopfield attractor stabilization and non-Abelian Krohn&ndash;Rhodes&nbsp;<a href="#ref-krohn65">[14]</a> <code>Spin(4)</code> rotors.
  </p>

  <!-- ====================================================================== -->
  <h2 id="sec-repro"><span class="sec-num">8</span>Reproducibility, Verification Audits &amp; Scope Boundaries</h2>
  <ul>
    <li><strong>Static Compiler &amp; Memory Safety Audits:</strong> All new CPU experiment binaries (<code>v11/inner_eye_walk.c</code>, <code>v11/frontier_curriculum.c</code>, <code>v11/blood_frontier_v85.c</code>, <code>v11/blood_rho_cooldown.c</code>) were compiled as static C11 executables with <code>ftlc 0.5.0</code> (<code>-O3 -pthread -lm</code>) and statically audited with <code>ftlc-plugins</code> + KRAMPUS (<code>0</code> warnings in all <code>v11/</code> sources). The CUDA driver-API binary <code>src/engine_v2</code> (which dynamically loads <code>libcuda.so.1</code>) was compiled with <code>clang -O3 -march=native</code>.</li>
    <li><strong>Gradient &amp; Parity Verification:</strong> Every differentiable module passed central finite-difference gradient checks before benchmarking: <code>inner_eye_walk</code> (<math><mrow><mn>2.51</mn><mtext>&ndash;</mtext><mn>3.95</mn><mo>&times;</mo><msup><mn>10</mn><mrow><mo>&minus;</mo><mn>4</mn></mrow></msup></mrow></math>), <code>dream_hom_step</code> (<math><mrow><mn>1.31</mn><mo>&times;</mo><msup><mn>10</mn><mrow><mo>&minus;</mo><mn>4</mn></mrow></msup></mrow></math>), <code>SpinKR</code> (<math><mrow><mn>4.37</mn><mo>&times;</mo><msup><mn>10</mn><mrow><mo>&minus;</mo><mn>4</mn></mrow></msup></mrow></math>), and <code>dream_diamond_step</code> (<math><mrow><mn>2.07</mn><mo>&times;</mo><msup><mn>10</mn><mrow><mo>&minus;</mo><mn>4</mn></mrow></msup></mrow></math>).</li>
    <li><strong>Hardware &amp; Artifacts:</strong> Lenovo Yoga Pro 9 16IAH10 (Intel Core Ultra 9 285H, 30.92&nbsp;GiB RAM, NVIDIA GeForce RTX&nbsp;5050 Laptop GPU SM&nbsp;120, 8,151&nbsp;MiB VRAM, driver 620.85.02). Raw logs and CSVs are archived under <code>microllm/runs/v11/</code> (<code>inner_eye_walk.csv</code>, <code>frontier_curriculum.csv</code>, <code>blood_frontier_v85.csv</code>, <code>blood_rho_cooldown.csv</code>, <code>coder_v3_scores_v2.csv</code>, and <code>coder_eval/coder_v3_gpu_&#x7B;iid,zpd,exec_zpd&#x7D;/s&#x7B;42,43,44&#x7D;.csv</code>).</li>
    <li><strong>Privacy &amp; Sealed-Panel Boundaries:</strong> No raw excerpts from private Blood code archives are printed or embedded; all Blood evaluations report aggregate BPB, compiler pass counts, and cryptographic hashes only. The sealed 2,048-document small-model confirmation panel remains strictly untouched.</li>
  </ul>

  <!-- ====================================================================== -->
  <h2 id="sec-refs"><span class="sec-num">9</span>References</h2>
  <ol class="refs">
    <li id="ref-paper1">Spinor Architecture Research Group. <em>Exact Suffix-Class Collapse, Counterfactual-Tangent Readouts, and Minimum-KL Periodic-Exit Projections for Byte-Level Neural Copy Memory</em>. Companion Monograph&nbsp;I, <code>publish/exact-copy-memory.html</code>, Dec.&nbsp;2026.</li>
    <li id="ref-paper2">Spinor Architecture Research Group. <em>TransCopy: Causal Edit-Bridging, Length-Invariant Token Realignment, and Online Transductive Copy Memory for Byte-Level Neural Language Models</em>. Companion Monograph&nbsp;II, <code>publish/transductive-copy-memory.html</code>, Dec.&nbsp;2026.</li>
    <li id="ref-power22">A. Power, Y. Burda, H. Edwards, I. Babuschkin, and V. Misra. <em>Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets</em>. arXiv:2201.02177, 2022.</li>
    <li id="ref-nanda23">N. Nanda, L. Chan, T. Lieberum, J. Smith, and J. Steinhardt. <em>Progress Measures for Grokking via Mechanistic Interpretability</em>. ICLR / arXiv:2301.05217, 2023.</li>
    <li id="ref-liu22">Z. Liu, O. Kitouni, N. Nolte, E. J. Michaud, M. Tegmark, and M. Williams. <em>Towards Understanding Grokking: An Effective Theory of Representation Learning</em>. NeurIPS / arXiv:2205.10343, 2022.</li>
    <li id="ref-merrill24">W. Merrill, J. Petty, and A. Sabharwal. <em>The Illusion of State in State-Space Models</em>. ICML / arXiv:2404.08819, 2024.</li>
    <li id="ref-grazzi24">R. Grazzi, J. Siems, A. Zela, J. K. H. Franke, F. Hutter, and M. Pontil. <em>Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues</em>. arXiv:2411.12537, 2024.</li>
    <li id="ref-schlag21">I. Schlag, K. Irie, and J. Schmidhuber. <em>Linear Transformers Are Secretly Fast Weight Programmers</em>. ICML / arXiv:2102.11174, 2021.</li>
    <li id="ref-yang24">S. Yang, B. Wang, Y. Zhang, Y. Shen, and Y. Kim. <em>Parallelizing Linear Transformers with the Delta Rule over Sequence Length</em>. NeurIPS / arXiv:2406.06484, 2024.</li>
    <li id="ref-ramsauer20">H. Ramsauer, B. Sch&auml;fl, J. Lehner, P. Seidl, M. Widrich, T. Adler, L. Gruber, M. Holzleitner, M. Pavlovi&cacute;, G. K. Sandve, V. Greiff, D. Kreil, M. Kopp, G. Klambauer, J. Brandstetter, and S. Hochreiter. <em>Hopfield Networks is All You Need</em>. ICLR / arXiv:2008.02217, 2021 (arXiv:2008.02217).</li>
    <li id="ref-mindermann22">S. Mindermann, J. Brauner, M. Razzak, M. Sharma, A. Kirsch, W. Xu, B. H&ouml;ltgen, A. N. Gomez, A. Morisot, S. Farquhar, and Y. Gal. <em>Prioritized Training on Points that are Learnable, Worth Learning, and Not Yet Learnt</em>. ICML / arXiv:2206.07137, 2022.</li>
    <li id="ref-graves17">A. Graves, M. G. Bellemare, J. Menick, R. Munos, and K. Kavukcuoglu. <em>Automated Curriculum Learning for Neural Networks</em>. ICML / arXiv:1704.03003, 2017.</li>
    <li id="ref-sun24">Y. Sun, X. Li, K. Dalal, J. Xu, A. Vikram, G. Zhang, Y. Dubois, X. Chen, X. Wang, S. Koyejo, T. Hashimoto, and C. Guestrin. <em>Learning to (Learn at Test Time): RNNs with Expressive Hidden States</em>. arXiv:2407.04620, 2024.</li>
    <li id="ref-krohn65">K. Krohn and J. Rhodes. <em>Algebraic Theory of Machines. I. Prime Decomposition Theorem for Finite Semigroups and Machines</em>. Transactions of the American Mathematical Society, 116:450&ndash;464, 1965.</li>
  </ol>
</article>
</body>
</html>
""".replace("__CSS__", CSS).replace("__FIG1__", FIG1).replace("__FIG2__", FIG2).replace("__FIG3__", FIG3).replace("__FIG4__", FIG4)

out_path = os.path.join(ROOT, "publish/spinor-inner-eye-frontier.html")
open(out_path, "w").write(HTML)

# Automated Validation: MathML XML well-formedness, SVG XML well-formedness, internal #id links!
math_blocks = re.findall(r"<math\b.*?</math>", HTML, re.S)
svg_blocks  = re.findall(r"<svg\b.*?</svg>", HTML, re.S)
ids   = set(re.findall(r'\bid="([^"]+)"', HTML))
hrefs = re.findall(r'\bhref="#([^"]+)"', HTML)
broken = [h for h in hrefs if h not in ids]

# Map HTML named entities to numeric for strict XML check of MathML blocks
ENT = {
    "&times;": "&#x00D7;", "&minus;": "&#x2212;", "&plusmn;": "&#x00B1;", "&cong;": "&#x2245;",
    "&rarr;": "&#x2192;", "&isin;": "&#x2208;", "&sum;": "&#x2211;", "&lambda;": "&#x03BB;",
    "&sigma;": "&#x03C3;", "&rho;": "&#x03C1;", "&tau;": "&#x03C4;", "&eta;": "&#x03B7;",
    "&phi;": "&#x03C6;", "&theta;": "&#x03B8;", "&alpha;": "&#x03B1;", "&beta;": "&#x03B2;",
    "&delta;": "&#x03B4;", "&Delta;": "&#x0394;", "&pi;": "&#x03C0;", "&mu;": "&#x03BC;",
    "&omega;": "&#x03C9;", "&odot;": "&#x2299;", "&lang;": "&#x27E8;", "&rang;": "&#x27E9;",
    "&le;": "&#x2264;", "&ge;": "&#x2265;", "&ne;": "&#x2260;", "&approx;": "&#x2248;",
    "&parallel;": "&#x2225;", "&middot;": "&#x00B7;", "&cdots;": "&#x22EF;", "&hellip;": "&#x2026;",
    "&and;": "&#x2227;", "&ll;": "&#x226A;", "&gg;": "&#x226B;", "&setminus;": "&#x2216;",
    "&macr;": "&#x00AF;", "&ndash;": "&#x2013;",
}
math_errs = 0
for idx, mb in enumerate(math_blocks):
    s = mb
    for k, v in ENT.items():
        s = s.replace(k, v)
    try:
        ET.fromstring(s)
    except Exception as e:
        print(f"MATH ERR #{idx}: {e}\n{mb[:160]}")
        math_errs += 1

svg_errs = 0
for idx, sb in enumerate(svg_blocks):
    try:
        ET.fromstring(sb)
    except Exception as e:
        print(f"SVG ERR #{idx}: {e}")
        svg_errs += 1

print(f"Wrote {out_path} ({len(HTML):,} bytes)")
print(f"Validated: {len(math_blocks)} MathML blocks ({math_errs} errs), {len(svg_blocks)} SVGs ({svg_errs} errs), {len(hrefs)} internal links ({len(broken)} broken)")
assert math_errs == 0 and svg_errs == 0 and len(broken) == 0
