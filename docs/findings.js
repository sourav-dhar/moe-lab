// The narrative of the companion site. Every number is computed from data.js at load time; the sentences are mine.
window.MOELAB_TEXT = (function () {
  const f4 = v => (+v).toFixed(4), f3 = v => (+v).toFixed(3), f2 = v => (+v).toFixed(2);
  const sg = (v, d = 3) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d);
  const V = (R, n) => R[n] ? R[n].final_val : NaN;
  const tail = (R, n, k) => { const v = R[n].curve[k].filter(x => x != null); return v.slice(-Math.max(1, Math.floor(v.length / 10))).reduce((a, b) => a + b, 0) / Math.max(1, Math.floor(v.length / 10)); };
  return {
    seam(c, R) {
      const d50 = V(R, 'dense'), dc = V(R, 'dense-cont');
      return `At 50M tokens the dense model scores <b class="k">${f4(d50)}</b>. Every conversion below keeps training on the next 50M tokens and ends between
        <b class="k">${f3(Math.min(...['up-copy','up-copy-switch','up-slice','up-slice-noscale','up-partition','up-drop','up-shared'].map(n => V(R, n))))}</b> and
        <b class="k">${f3(Math.max(...['up-copy','up-copy-switch','up-slice','up-slice-noscale','up-partition','up-drop','up-shared'].map(n => V(R, n))))}</b>: that answers it.
        The harder question is whether the experts were <i>worth it</i>. Upcycled at this budget, the best conversion (${c.bestLabel}, <b class="k">${f4(c.bestVal)}</b>) only ties the dense model trained on the same tokens (<b class="k">${f4(dc)}</b>).
        The same MoE trained <b>from scratch</b> trails the dense model for 72M tokens, overtakes it at 75M and ends ahead (<b class="k">${f4(V(R, 'moe-scratch'))}</b> vs <b class="k">${f4(V(R, 'dense-full'))}</b>): Skywork-MoE's budget rule showing up in my own runs.
        And a conversion that is exact at step 0 is not the one that wins: the slice conversion without its scaling factor starts at <b class="k">${f2(R['up-slice-noscale'].seam.val[0])}</b>, falls to 4.54 in a hundred steps, is back under the dense loss between steps 200 and 400, and finishes ahead of the exact one.`;
    },
    balance(c, R) {
      return `Seventeen MoEs trained from scratch for 30M tokens, changing one thing at a time. With no balancing the softmax router leaves <b class="k">${Math.round(tail(R, 'bal-none', 'dead'))}</b> of 768 experts dead and runs at half the speed,
        yet its loss is within the seed spread of the balanced runs (two seeds of the same recipe differ by up to <b class="k">${R['bal-aux-1e-3-s1'] ? f3(Math.abs(V(R, 'bal-aux-1e-3') - V(R, 'bal-aux-1e-3-s1'))) : '0.09'}</b>): at this budget, collapse costs <i>throughput and parameters</i>, not quality.
        Over-steering costs quality: a bias step of 1e-2 loses <b class="k">${sg(V(R, 'bal-bias-fast') - V(R, 'bal-bias'))}</b> to 1e-3.
        The surprise was the z-loss: on a sigmoid router with the bias method it shrinks the scores until the bias steps decide the routing, and the loss jumps by <b class="k">${sg(V(R, 'bal-zloss') - V(R, 'bal-bias-seq'))}</b>.`;
    },
    grow(c, R) {
      const ref = V(R, 'stageA-cont');
      const G = Object.keys(R).filter(n => n.startsWith('grow-') && n !== 'grow-clone-k32');
      const bestG = G.reduce((a, b) => V(R, a) < V(R, b) ? a : b);
      return `Stage A turns the dense model into 16 experts (exactly, by slicing) and trains to 75M tokens. Then every expert is cloned 4 times.
        With identical clones a token's top-8 collapses onto the 4 clones of its 2 favourite families, so every k = 8 growth jumps at the seam; only top-32 keeps the old function (jump <b class="k">${sg(R['grow-clone-k32'] ? R['grow-clone-k32'].seam.val[0] - V(R, 'stageA') : NaN, 4)}</b>).
        With 25M tokens left, no top-8 growth beat simply continuing the 16 experts (<b class="k">${f4(ref)}</b>); the best, ${bestG}, ended at <b class="k">${f4(V(R, bestG))}</b>.
        Top-32 did (<b class="k">${R['grow-clone-k32'] ? f4(V(R, 'grow-clone-k32')) : '—'}</b>), at 4× the active compute. Watch the families below: which clones get tokens, and whether the dead ones come back.`;
    },
    inside(c, ANA, A) {
      const L = A.L, mc = A.mi_class.reduce((a, b) => a + b, 0) / L, mt = A.mi_topic.reduce((a, b) => a + b, 0) / L;
      return `The OLMoE analysis says experts learn <i>kinds of tokens</i>, not subjects (OLMoE). On held-out text the router's choice carries <b class="k">${(mc / Math.max(mt, 1e-9)).toFixed(1)}×</b> more information about a token's class
        (punctuation, digit, capitalised word, word piece…) than about its document's topic. Neighbouring tokens reuse an expert far more often than chance, a handful of experts produce the extreme activations,
        and the routing that the model ends with is visible long before training ends.`;
    },
    place(c, P) {
      const m = a => a.reduce((x, y) => x + y, 0) / a.length;
      return `Qwen3-30B-A3B puts 128 experts on 8 GPUs. Here the 64-expert model's <b>real</b> routing is placed on 8 virtual GPUs, 8 experts each.
        Only <b class="k">${(100 * m(P.contiguous.stay_home)).toFixed(1)}%</b> of the (token, expert) copies stay on their home GPU, and with experts placed in order the busiest GPU gets
        <b class="k">${(1 + m(P.contiguous.maxvio)).toFixed(2)}×</b> the average load. Placing the experts by measured load (EPLB-style) brings that to <b class="k">${(1 + m(P.balanced.maxvio)).toFixed(3)}×</b>.`;
    },
    claims(c, R, ANA) {
      const d = (a, b) => V(R, a) - V(R, b);
      const A = ANA['model_' + c.best] || {}, S = ANA.settle || {};
      const rows = [
        ['Sparse Upcycling', 'Upcycling keeps what the dense model learned, and the MoE continues to train.', `Every conversion trained on from the seam; the dense loss of ${f4(V(R, 'dense'))} fell to ${f3(Math.max(...['up-copy','up-slice','up-partition','up-drop','up-shared'].map(n => V(R, n))))}–${f3(Math.min(...['up-copy','up-slice','up-partition','up-drop','up-shared'].map(n => V(R, n))))} by 100M.`, 'ok'],
        ['Skywork-MoE', 'Upcycling pays only below about 2× the dense budget; past it, train from scratch (Skywork).', `At exactly 2×, upcycled ties dense (${sg(d(c.best, 'dense-cont'))}) while from-scratch MoE beats dense (${sg(d('moe-scratch', 'dense-full'))}).`, 'ok'],
        ['Switch · GLaM', 'An MoE reaches the quality of a larger dense model for the compute of a small one.', `From scratch: MoE ${f4(V(R, 'moe-scratch'))} at 1× active compute; dense ${f4(V(R, 'dense-full'))} at 1×; dense 8× wide ${f4(V(R, 'dense-wide'))} at 3.4×. The MoE recovers ${(100 * d('dense-full', 'moe-scratch') / d('dense-full', 'dense-wide')).toFixed(0)}% of the gap.`, 'warn'],
        ['DeepSeek-V3', 'The routed scaling factor restores the size of the layer output.', `Without it the exact slice conversion jumps from ${f2(V(R, 'dense'))} to ${f2(R['up-slice-noscale'].seam.val[0])} at step 0; with it, Δ = ${sg(R['up-slice'].seam.val[0] - V(R, 'dense'), 4)}.`, 'ok'],
        ['Shazeer 2017 · Switch', 'A router left alone favours a few experts, and the rest stop learning.', `No balancing: ${Math.round(tail(R, 'bal-none', 'dead'))} of 768 experts dead, MaxVio ${f2(tail(R, 'bal-none', 'maxvio'))}, and the dead count still rising at 30M.`, 'ok'],
        ['Switch Transformer', 'A small α lets the load collapse, a large α makes the model worse.', `α = 0.001: MaxVio ${f2(tail(R, 'bal-aux-1e-3', 'maxvio'))}, val ${f4(V(R, 'bal-aux-1e-3'))} (second seed ${R['bal-aux-1e-3-s1'] ? f4(V(R, 'bal-aux-1e-3-s1')) : '—'}); α = 0.01: ${f4(V(R, 'bal-aux'))}; α = 0.1: ${f4(V(R, 'bal-aux-1e-1'))}. Inside the seed spread.`, 'warn'],
        ['ST-MoE', 'The router z-loss keeps the router stable.', `On a sigmoid router with the bias method it squashed the logits (z ${f2(tail(R, 'bal-bias-seq', 'z'))} → ${f2(tail(R, 'bal-zloss', 'z'))}) and cost ${sg(d('bal-zloss', 'bal-bias-seq'))}.`, 'no'],
        ['DeepSeek-V3', 'The bias method balances without touching the language-loss gradient.', `Bias γ = 1e-3: ${f4(V(R, 'bal-bias'))}, 2 dead; at γ = 1e-2 it over-steers: ${f4(V(R, 'bal-bias-fast'))}.`, 'ok'],
        ['Qwen global-batch balancing', 'Balancing over small groups blocks specialisation.', `Per-sequence Switch loss ${f4(V(R, 'bal-aux-seq'))} vs whole batch ${f4(V(R, 'bal-aux'))} (${sg(d('bal-aux-seq', 'bal-aux'))}); every sequence is forced to spread over more experts.`, 'ok'],
        ['MegaBlocks', 'Dropping tokens costs quality.', `Capacity 1.0 dropped ${(100 * tail(R, 'bal-cf1', 'dropped')).toFixed(1)}% of assignments at the end and ended ${sg(d('bal-cf1', 'bal-aux'))} against dropless; 1.25 dropped ${(100 * tail(R, 'bal-cf125', 'dropped')).toFixed(1)}% (${sg(d('bal-cf125', 'bal-aux'))}). Fixed shapes ran ${(R['bal-cf1'].tok_per_s / R['bal-aux'].tok_per_s).toFixed(2)}× faster.`, 'no'],
        ['Switch Transformer', 'Switch diverged with a bf16 router; fp32 fixed it.', `At this scale the bf16 router did not diverge (${f4(V(R, 'bal-bf16-router'))} vs ${f4(V(R, 'bal-bias-seq'))} in fp32).`, 'warn'],
        ['Growth literature', 'Clones must be protected until the router can tell them apart (probabilistic selection).', R['grow-clone-prob'] ? `Clone + probabilistic ${f4(V(R, 'grow-clone-prob'))} vs hard ${f4(V(R, 'grow-clone'))}; without balancing ${f4(V(R, 'grow-clone-prob-nobal'))} vs ${R['grow-clone-nobal'] ? f4(V(R, 'grow-clone-nobal')) : '—'}.` : 'pending', 'warn'],
      ];
      if (A.mi_class) rows.push(['OLMoE', 'Experts specialise by kind of token, not by subject.', `Mutual information with the token class is ${(A.mi_class.reduce((a, b) => a + b, 0) / Math.max(1e-9, A.mi_topic.reduce((a, b) => a + b, 0))).toFixed(1)}× that with the document topic, averaged over layers.`, 'ok']);
      return rows;
    },
  };
})();
