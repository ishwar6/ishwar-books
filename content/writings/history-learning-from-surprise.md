---
title: "Learning From Surprise: Critics, Q-Values and Backgammon"
description: "How a pole on a cart, a weather forecast and the question of how animals learn gave us actor-critic, TD learning, Q-learning, TD-Gammon and the policy gradient, from 1979 to 2000."
date: 2027-01-01
tags: [history, reinforcement-learning, deep-learning]
series: "How AI Got Here"
series_part: 19
motif: waves
accent: "#7cb7ff"
---

In the late 1970s, Harry Klopf of the US Air Force had an unusual idea about the brain. Most theories said that a brain tries to stay in balance. Klopf thought that it wants *more*: each nerve cell looks for pleasure and avoids pain. He helped to find money to test it at the University of Massachusetts. There he brought two people together: Andrew Barto and a student, Richard Sutton.

They were asked to check if the idea was any good. By the end of 1979 they had found something simpler below it, and hardly anyone was working on it:

> "This was simply the idea of a learning system that wants something, that adapts its behavior in order to maximize a special signal from its environment."
>
> Richard Sutton and Andrew Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html), preface, Turing Award 2024

[Trial and error](reinforcement-learning-history.md) was old. They saw that it had never been worked out. This page tells what came of it in twenty years.

> [!TIP] The whole idea in one minute
> Do not wait for the end to learn. Compare what you expected a moment ago with what you expect now. The difference is a **surprise**, and it is enough to learn from. **TD learning** learns the value of a state this way, and **Q-learning** the value of an action. An **actor-critic** uses the surprise to train a second part that chooses. **Policy gradients** change the choices directly.

## 1983: an actor and a critic

Hold a broom upright on your hand. You must move all the time, and when it falls, it is too late to ask which move was the wrong one. In 1983 Barto, Sutton and Charles Anderson gave [this problem](https://doi.org/10.1109/TSMC.1983.6313077) to a program. It had a pole on a cart. Fifty times a second it chose a push to the left or to the right. 

The only reward was $$-1$$ when the pole fell or the cart ran off the track. Michie and Roger Chambers had used the same task in 1968.

Their program had two parts. The **actor** chooses the push. The **critic** learns to say how good the present moment is. When its opinion drops and no reward makes up for it, the last push was probably bad, even if the pole still stands. So the critic turns one rare signal into a small judgement at every step.

<figure class="fig"><svg viewBox="0 0 720 340" role="img" aria-label="The actor sends actions to the environment. The critic turns the reward into a TD error, which tells the actor whether the action was better or worse than expected."><text class="t-title" x="10" y="22">Actor-critic: one network acts, one network judges</text><rect class="box-on" x="40" y="60" width="180" height="70" rx="6"/><text class="t-note" x="130" y="91" text-anchor="middle">actor  π(a | s)</text><text class="t-muted" x="130" y="108" text-anchor="middle">the policy</text><rect class="box-2" x="500" y="60" width="180" height="70" rx="6"/><text class="t-note" x="590" y="99.5" text-anchor="middle">environment</text><rect class="box-3" x="270" y="200" width="180" height="70" rx="6"/><text class="t-note" x="360" y="231" text-anchor="middle">critic  V(s)</text><text class="t-muted" x="360" y="248" text-anchor="middle">the value estimate</text><polyline class="edge-on" points="220,85 500,85"/><polygon class="arrow-on" points="500.0,85.0 492.0,89.0 492.0,81.0"/><text class="t-note" x="360" y="77" text-anchor="middle">action a</text><polyline class="edge-2" points="590,130 590,235 450,235"/><polygon class="arrow-2" points="450.0,235.0 458.0,231.0 458.0,239.0"/><text class="t-note" x="598" y="190">r, s′</text><text class="t-note" x="360" y="300" text-anchor="middle">TD error  δ = r + γ V(s′) − V(s)</text><polyline class="edge-on" points="270,235 130,235 130,130"/><polygon class="arrow-on" points="130.0,130.0 134.0,138.0 126.0,138.0"/><text class="t-muted" x="30" y="190">"better than</text><text class="t-muted" x="30" y="206">expected by δ"</text><text class="t-muted" x="360" y="322" text-anchor="middle">The actor makes the action more likely if δ &gt; 0, less likely if δ &lt; 0. The critic moves V(s) toward r + γ V(s′).</text></svg><figcaption>The critic's message to the actor is the surprise: better or worse than expected.</figcaption></figure>

We rebuilt it with the constants of the paper. It sees only in which of 162 boxes the situation lies, for example "pole slightly left, moving right". We ran it with the critic and without:

[![Terminal: at try 100 the pole stands for half a second without the critic, and for many minutes with it](/img/writings/history/h5_pole-run.png)](/img/writings/history/h5_pole-run.png)

On the next chart, each line going up means ten times as long. So seconds and hours fit on one picture.

<figure class="fig"><svg viewBox="0 0 720 358" role="img" aria-label="Time the pole stands against the number of the try. Without a critic it stays near half a second. With a critic it grows from 0.4 seconds to about half an hour."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="74" y1="304.0" x2="514" y2="304.0"/><text class="t-tick" x="66.0" y="308.0" text-anchor="end">0.1 s</text><line class="grid" x1="74" y1="250.0" x2="514" y2="250.0"/><text class="t-tick" x="66.0" y="254.0" text-anchor="end">1 s</text><line class="grid" x1="74" y1="196.0" x2="514" y2="196.0"/><text class="t-tick" x="66.0" y="200.0" text-anchor="end">10 s</text><line class="grid" x1="74" y1="142.0" x2="514" y2="142.0"/><text class="t-tick" x="66.0" y="146.0" text-anchor="end">1.7 min</text><line class="grid" x1="74" y1="88.0" x2="514" y2="88.0"/><text class="t-tick" x="66.0" y="92.0" text-anchor="end">17 min</text><line class="grid" x1="74" y1="34.0" x2="514" y2="34.0"/><text class="t-tick" x="66.0" y="38.0" text-anchor="end">2.8 h</text><text class="t-tick" x="74.0" y="324.0" text-anchor="middle">1</text><text class="t-tick" x="180.7" y="324.0" text-anchor="middle">25</text><text class="t-tick" x="291.8" y="324.0" text-anchor="middle">50</text><text class="t-tick" x="402.9" y="324.0" text-anchor="middle">75</text><text class="t-tick" x="514.0" y="324.0" text-anchor="middle">100</text><polyline class="l1" points="74.0,269.8 78.4,279.9 82.9,287.7 87.3,275.3 91.8,263.2 96.2,266.3 100.7,262.8 105.1,263.6 109.6,273.3 114.0,265.3 118.4,270.3 122.9,272.1 127.3,260.1 131.8,272.1 136.2,274.0 140.7,274.0 145.1,269.3 149.6,270.3 154.0,264.9 158.4,272.1 162.9,266.7 167.3,270.9 171.8,266.7 176.2,270.3 180.7,259.7 185.1,269.8 189.6,267.2 194.0,272.1 198.4,263.2 202.9,270.9 207.3,255.8 211.8,254.9 216.2,259.0 220.7,253.8 225.1,258.7 229.6,243.5 234.0,265.8 238.4,270.3 242.9,268.2 247.3,245.3 251.8,259.7 256.2,278.2 260.7,270.9 265.1,264.9 269.6,278.2 274.0,263.6 278.4,255.5 282.9,255.2 287.3,256.1 291.8,246.9 296.2,272.7 300.7,259.4 305.1,256.4 309.6,263.6 314.0,262.0 318.4,265.8 322.9,265.8 327.3,280.7 331.8,274.0 336.2,271.5 340.7,263.2 345.1,270.9 349.6,256.4 354.0,252.5 358.4,269.3 362.9,269.3 367.3,271.5 371.8,259.0 376.2,260.1 380.7,260.8 385.1,278.2 389.6,256.1 394.0,255.8 398.4,251.5 402.9,258.4 407.3,257.1 411.8,266.3 416.2,256.4 420.7,272.1 425.1,270.9 429.6,275.3 434.0,271.5 438.4,260.1 442.9,263.2 447.3,267.7 451.8,253.8 456.2,258.7 460.7,258.4 465.1,257.1 469.6,259.7 474.0,255.2 478.4,262.8 482.9,272.7 487.3,276.7 491.8,279.0 496.2,272.7 500.7,259.4 505.1,278.2 509.6,260.8 514.0,264.5"/><circle class="s1 ring" cx="514.0" cy="264.5" r="5"/><polyline class="l2" points="74.0,269.8 78.4,281.6 82.9,287.7 87.3,275.3 91.8,258.7 96.2,240.8 100.7,250.2 105.1,249.8 109.6,241.0 114.0,247.3 118.4,254.4 122.9,250.5 127.3,243.5 131.8,257.7 136.2,257.7 140.7,227.3 145.1,242.3 149.6,226.3 154.0,227.8 158.4,228.0 162.9,224.1 167.3,217.3 171.8,221.9 176.2,218.4 180.7,209.1 185.1,212.3 189.6,211.2 194.0,210.5 198.4,206.4 202.9,207.4 207.3,206.9 211.8,209.7 216.2,209.2 220.7,208.9 225.1,206.3 229.6,208.1 234.0,206.5 238.4,207.4 242.9,207.0 247.3,205.4 251.8,200.1 256.2,201.3 260.7,201.1 265.1,196.6 269.6,202.9 274.0,200.8 278.4,199.3 282.9,198.8 287.3,195.4 291.8,186.7 296.2,198.8 300.7,200.3 305.1,195.0 309.6,187.3 314.0,178.6 318.4,174.3 322.9,172.2 327.3,172.7 331.8,179.4 336.2,175.1 340.7,172.9 345.1,171.2 349.6,174.2 354.0,171.5 358.4,174.1 362.9,174.2 367.3,169.4 371.8,168.5 376.2,166.6 380.7,161.8 385.1,171.3 389.6,156.8 394.0,161.0 398.4,161.0 402.9,149.7 407.3,153.7 411.8,134.3 416.2,133.4 420.7,131.4 425.1,133.0 429.6,151.9 434.0,148.0 438.4,119.3 442.9,105.7 447.3,104.7 451.8,107.6 456.2,89.1 460.7,107.6 465.1,99.4 469.6,79.5 474.0,79.5 478.4,85.8 482.9,85.8 487.3,85.8 491.8,85.8 496.2,85.8 500.7,85.8 505.1,85.8 509.6,85.8 514.0,75.0"/><circle class="s2 ring" cx="514.0" cy="75.0" r="5"/><text class="t-note" x="528.0" y="71.0" text-anchor="start">actor and critic:</text><text class="t-note" x="528.0" y="89.0" text-anchor="start">29 minutes</text><text class="t-note" x="528.0" y="260.5" text-anchor="start">actor alone:</text><text class="t-note" x="528.0" y="278.5" text-anchor="start">0.5 seconds</text><text class="t-tick" x="294.0" y="346.0" text-anchor="middle">number of the try</text><text class="t-tick" x="14.0" y="20.0" text-anchor="start">the pole stands for (log scale)</text></svg><figcaption>How long the pole stands, the middle one of 20 runs. A run ends after 100 tries or 2.8 hours in all. If the pole still stands then, we use that time for the tries that are left. So the last orange points are partly estimates.</figcaption></figure>

At the first try, both drop the pole after 0.4 seconds. Without the critic, try 100 is hardly better: 0.5 seconds. With it, the middle value is 29 minutes.

That value is partly an estimate. In 11 of the 20 runs, the program had not used up its 100 tries when the 2.8 hours were over. For those we carried the time of the last try forward. The authors report the same picture. Note what we did not test: a real cart, noise, or other tasks.

## 1988: learn from the next guess

### The idea

Sutton explains it with a weather forecast. Each day of the week you say how likely rain is on Saturday. On Monday you say 50%, on Tuesday 75%.

Must you wait for Saturday to learn? No. If Tuesday's guess is better informed, Monday's was too low, and you can correct it on Tuesday.

<figure class="fig sketch"><svg viewBox="0 0 600 352" role="img" aria-label="Forecasts for rain on Saturday: Monday 50, Tuesday 75, Wednesday 60, Friday 90 percent, and on Saturday it rains. Each forecast is pulled towards the next one."><path class="sk-l0" d="M19.1 295.4 C132.8 297.8, 244.1 297.7, 579.3 295.4 M19.8 295.9 C215.3 298.8, 411.7 298.8, 580 295.7"/><circle class="sk-f1" cx="66" cy="238" r="13"/><path class="sk-l1" d="M72.4 226.3 C74.7 227.5, 76.1 231, 77.1 233.4 C78.1 235.9, 79.2 238.4, 78.5 241 C77.9 243.5, 75.7 247.1, 73.2 248.9 C70.7 250.7, 66.3 252.1, 63.5 251.7 C60.8 251.4, 57.9 248.8, 56.5 246.7 C55 244.6, 55 241.8, 54.8 239.1 C54.6 236.4, 53.8 232.7, 55.1 230.5 C56.4 228.3, 59.4 226.4, 62.5 226 C65.5 225.6, 71.2 227.4, 73.4 228.3 C75.6 229.2, 75.6 231, 75.6 231.2 M68.9 225.8 C71.3 226.5, 73.6 229.6, 75.4 231.9 C77.2 234.3, 80.1 237.5, 79.7 240 C79.3 242.4, 75 244.7, 72.8 246.5 C70.7 248.3, 69.2 250.9, 66.9 250.9 C64.6 251, 60.8 248.9, 58.9 247 C57 245.1, 56.1 242.3, 55.5 239.5 C54.9 236.8, 54.3 232.6, 55.4 230.4 C56.4 228.2, 59.3 226.9, 61.7 226.2 C64.1 225.4, 68.7 226.3, 69.8 225.9 C71 225.6, 69 224, 68.7 224.1"/><text class="sk-t sk-b" x="66" y="326" font-size="20" text-anchor="middle">Mon</text><text class="sk-t sk-c1 sk-b" x="66" y="278" font-size="20" text-anchor="middle">50%</text><path class="sk-l0 sk-dash" d="M83.7 238.7 C100.9 221, 114.7 207.7, 165.9 160 M84.2 238.4 C115.8 207, 148.4 177.6, 165.9 161.4"/><path class="sk-l2 sk-thick" d="M32.4 237.6 C32.4 233, 34.1 225.2, 31.9 206.1 M34.6 237.6 C33 229.8, 33.5 222.9, 33.1 204.6"/><path class="sk-l2" d="M34.6 203.5 C35.6 206.5, 37.5 208.8, 40.4 215.3 M34.3 204.4 C35.9 207, 37.5 209.5, 40.6 215.2"/><path class="sk-l2" d="M34.1 204.6 C31.9 206.2, 31 208.9, 27.5 214.6 M33.7 204.1 C32.4 207.2, 30.6 209.7, 27.3 215.2"/><circle class="sk-f1" cx="183" cy="160.5" r="13"/><path class="sk-l1" d="M185.2 149 C187.8 149.4, 191.5 151.2, 193.1 152.8 C194.7 154.5, 195.2 156.6, 195 159.1 C194.9 161.6, 193.9 165.5, 192.2 167.7 C190.5 170, 187.3 171.9, 184.9 172.4 C182.5 172.8, 180.2 171.6, 177.8 170.5 C175.4 169.3, 171.8 168, 170.7 165.6 C169.6 163.1, 170.1 158.2, 171.1 155.8 C172.1 153.4, 174 152.1, 176.6 151 C179.1 149.9, 184.7 149.5, 186.4 149.2 C188.1 149, 187 149.4, 186.9 149.3 M177 150.3 C178.9 148.8, 182.5 147, 184.9 147.6 C187.2 148.2, 189.1 151.6, 191 153.8 C192.8 156, 196 158.4, 196 161 C196.1 163.6, 193.4 167.6, 191.3 169.4 C189.2 171.2, 185.8 171.2, 183.6 171.7 C181.4 172.3, 180.2 173.7, 178.3 172.7 C176.5 171.7, 173.4 169, 172.5 166 C171.5 163, 172.2 157.5, 172.7 154.8 C173.2 152, 175 150.5, 175.5 149.7 C176 148.8, 175.3 149.7, 175.9 149.8"/><text class="sk-t sk-b" x="183" y="326" font-size="20" text-anchor="middle">Tue</text><text class="sk-t sk-c1 sk-b" x="191" y="200.5" font-size="20" text-anchor="middle">75%</text><path class="sk-l0 sk-dash" d="M198.8 159.9 C218.5 168.1, 231 181.2, 280.8 206.4 M200.9 161.3 C224.2 175.9, 249.5 189.8, 283 206.5"/><path class="sk-l2 sk-thick" d="M151.9 158.8 C149.9 168.9, 150.4 172, 151.1 196.6 M151.3 160.5 C151.9 171.6, 150.5 181.9, 150.2 193.7"/><path class="sk-l2" d="M150.9 195.1 C150 192.5, 148.7 189.4, 144.8 183.5 M151.2 194.2 C148.8 190.7, 146.6 187.2, 144.2 183"/><path class="sk-l2" d="M150.4 194.7 C151.8 192.2, 153.1 189.5, 157.1 182.8 M151.4 194.7 C153.2 190.4, 155.6 186.5, 157.8 183.7"/><circle class="sk-f1" cx="300" cy="207" r="13"/><path class="sk-l1" d="M297.8 193.5 C300.2 193.1, 303.5 194.6, 305.9 196.3 C308.4 197.9, 311.4 201.1, 312.5 203.5 C313.5 205.9, 313.5 208, 312.4 210.7 C311.3 213.3, 308.4 217.6, 305.9 219.3 C303.4 220.9, 300.2 221, 297.5 220.5 C294.9 219.9, 291.5 218.2, 290 216 C288.4 213.8, 288.1 210.3, 288.3 207.2 C288.5 204.2, 288.9 200, 291.3 197.7 C293.7 195.4, 300.2 193.6, 302.8 193.3 C305.3 193, 306.9 195.3, 306.5 195.7 M297.9 195 C300.6 194.5, 303.7 195.2, 305.7 196.2 C307.8 197.1, 309.1 198.4, 310 200.6 C311 202.9, 311.9 206.8, 311.5 209.5 C311.1 212.1, 309.8 214.9, 307.6 216.6 C305.5 218.2, 301.2 219.4, 298.7 219.5 C296.2 219.6, 294.8 218.9, 292.7 217.1 C290.6 215.2, 286.9 211.6, 286.2 208.7 C285.6 205.7, 286.8 201.8, 288.7 199.3 C290.5 196.8, 296.2 194.2, 297.4 193.6 C298.6 193, 295.6 195.7, 295.8 195.8"/><text class="sk-t sk-b" x="300" y="326" font-size="20" text-anchor="middle">Wed</text><text class="sk-t sk-c1 sk-b" x="300" y="247" font-size="20" text-anchor="middle">60%</text><path class="sk-l0 sk-dash" d="M318.3 205.1 C336 186.5, 351.6 169, 400 113.4 M317.6 205.9 C335.5 187.1, 351.3 169.2, 400.1 114.3"/><path class="sk-l2 sk-thick" d="M267.1 208.4 C267.4 201.6, 266.5 192.7, 265.9 175 M268 207.3 C267.6 198.5, 268.6 191.4, 267.3 173.1"/><path class="sk-l2" d="M267.2 173.1 C269.9 175.4, 270.8 177.3, 274.4 184.2 M268.1 172.8 C269.3 175.5, 271.2 178.2, 274.6 184.1"/><path class="sk-l2" d="M268.3 172.7 C266.3 175, 266 177.4, 261.5 183.6 M268.3 173.3 C266.5 176.4, 264.7 179.2, 261.4 184"/><circle class="sk-f1" cx="417" cy="114" r="13"/><path class="sk-l1" d="M410.6 102.2 C412.8 100.9, 417.7 100.5, 420.3 101.2 C423 101.9, 425 104.2, 426.5 106.3 C427.9 108.3, 429.2 110.5, 429.2 113.3 C429.2 116.1, 427.9 120.7, 426.3 123.1 C424.8 125.5, 422.4 126.9, 419.7 127.5 C417 128, 412.7 128.1, 410.2 126.4 C407.7 124.7, 405.5 120.4, 404.6 117.3 C403.7 114.3, 403.5 111, 404.9 108.2 C406.2 105.5, 410.9 102.1, 412.8 100.9 C414.7 99.7, 415.9 100.8, 416.1 100.9 M415.7 101 C418.4 100.5, 424.1 101.1, 426.2 102.9 C428.4 104.7, 428.4 108.8, 428.4 111.9 C428.4 115.1, 427.6 119.3, 426.2 121.8 C424.8 124.3, 422.3 126.1, 420.2 127 C418.1 127.8, 415.9 127.8, 413.9 126.9 C411.8 125.9, 409.3 123.6, 407.6 121.1 C406 118.5, 404 114.2, 404.1 111.4 C404.3 108.7, 406.7 106.7, 408.7 104.6 C410.7 102.5, 415 99.7, 416.2 98.9 C417.4 98.1, 415.6 99.1, 415.9 99.7"/><text class="sk-t sk-b" x="417" y="326" font-size="20" text-anchor="middle">Fri</text><text class="sk-t sk-c1 sk-b" x="417" y="154" font-size="20" text-anchor="middle">90%</text><path class="sk-l0 sk-dash" d="M433.4 115.2 C449.7 110.1, 468.4 102.3, 514.8 82.4 M434.4 113.3 C460 105.6, 484.8 96.3, 515 82"/><path class="sk-l2 sk-thick" d="M386.6 114.1 C385.3 108.4, 387.5 101.2, 385.2 82 M384.8 114.7 C386 103, 385 91.4, 384.4 80.9"/><path class="sk-l2" d="M385.1 79.6 C387 82.3, 387.4 84.8, 392.2 91.2 M385.1 80 C387.5 84, 389.4 87.6, 391.7 91.4"/><path class="sk-l2" d="M384.7 79.2 C383.4 82, 382.6 84.9, 377.7 90.6 M385.2 79.7 C382.4 84.2, 380.1 88.6, 378.4 91.3"/><circle class="sk-f3" cx="534" cy="83" r="13"/><path class="sk-l3" d="M536.4 71.5 C538.7 72.3, 542.2 74.1, 544 76.3 C545.8 78.5, 547.7 82.1, 547.3 84.9 C546.9 87.7, 543.6 91.4, 541.6 93.1 C539.6 94.8, 537.9 95.1, 535.4 95 C532.9 95, 528.9 94.1, 526.6 92.8 C524.4 91.5, 522.5 89.6, 521.9 87 C521.3 84.4, 521.8 80.1, 523 77.4 C524.2 74.6, 526.4 71.6, 529 70.6 C531.6 69.6, 536.7 71.2, 538.3 71.3 C539.9 71.5, 538.7 71.3, 538.5 71.4 M536.8 71.3 C538.9 72, 541.4 74.2, 542.9 76.6 C544.4 79, 545.8 83.1, 545.9 85.6 C546 88.1, 545.1 89.7, 543.4 91.6 C541.8 93.6, 538.7 96.8, 535.8 97.2 C532.9 97.6, 528.1 95.9, 526 94.1 C523.9 92.2, 523.8 88.8, 523.3 85.9 C522.8 83.1, 521.9 79.3, 522.9 76.7 C523.9 74.1, 526.7 71.3, 529.2 70.5 C531.8 69.6, 537.1 71.6, 538.3 71.8 C539.4 71.9, 536.1 71.2, 536 71.3"/><text class="sk-t sk-b" x="534" y="326" font-size="20" text-anchor="middle">Sat</text><text class="sk-t sk-c3 sk-b" x="534" y="123" font-size="20" text-anchor="middle">rain</text><text class="sk-t sk-c2 sk-b" x="20" y="34" font-size="20" text-anchor="start">orange: how the next guess corrects this one</text></svg><figcaption>Each guess is corrected by the next one. Only the last one is corrected by the weather.</figcaption></figure>

> [!PAPER] Sutton (1988), Learning to Predict by the Methods of Temporal Differences · Abstract · page 9
> [![The abstract of Sutton's 1988 paper, with difference between temporally successive predictions and Samuel's checker player highlighted](/img/writings/history/h-sutton88.png)](/img/writings/history/h-sutton88.png)
>
> **What it says:** conventional methods assign credit "by means of the difference between predicted and actual outcomes". The new methods use "the difference between temporally successive predictions". Such methods had appeared in "Samuel's checker player" and elsewhere, but had "remained poorly understood".
>
> **What it means:**
>
> The old way waits for the final outcome and compares every prediction with it. TD compares each prediction with the very next one. That lets an agent learn during a game, not only at the end. Sutton also proved for some special cases that it arrives at the right values.

He gave credit to Samuel. Later he and Barto also found an [earlier rule of this kind](http://incompleteideas.net/book/RLbook2020.pdf), by Ian Witten, sent to a journal in 1974. The update fits in one line:

$$
V(s) \leftarrow V(s) + \alpha \big[\, r + \gamma\, V(s') - V(s) \,\big]
$$

The agent was in state $$s$$, got reward $$r$$, and landed in $$s'$$. The bracket is the **TD error**: what the agent now believes, $$r + \gamma V(s')$$, minus what it believed before, $$V(s)$$. The **learning rate** $$\alpha$$ (alpha), between 0 and 1, sets how far to move toward the new belief. The arrow means "replace with".

> [!DEFINITION] TD error
> The difference $$\delta = r + \gamma V(s') - V(s)$$ between the reward plus the estimated value of the next state, and the estimated value of the current state. It is positive when things went better than expected and negative when they went worse.

Take the [corridor of five cells](reinforcement-learning-history.md#the-value-of-a-state), with a goal at the right end. Every value is 0 and $$\alpha = 0.5$$. The agent steps from cell 3 into the goal and gets 1. The TD error is $$1 + 0.9 \times 0 - 0 = 1$$, so $$V(3)$$ becomes 0.5. 

In the next episode, it steps from cell 2 to cell 3 with reward 0. Now the error is $$0 + 0.9 \times 0.5 - 0 = 0.45$$, so $$V(2)$$ becomes 0.225. The good news travels backwards, one step per visit, with no model of the world at all.

### The same signal in the brain

In 1997, Wolfram Schultz, Peter Dayan and Read Montague put this equation beside [recordings from monkeys](https://doi.org/10.1126/science.275.5306.1593). Certain nerve cells, which use the substance dopamine, fired when a drop of juice came as a surprise.

After training, a light announced the juice. Now the burst came at the light, and no longer at the juice. When the promised juice did not come, they became quieter than normal at that moment.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="Three time lines of a dopamine cell. Juice without warning: it fires at the juice. Light, then juice: it fires at the light only. Light, no juice: it fires at the light and goes quiet when the juice was due."><text class="sk-t sk-b" x="14" y="34" font-size="20" text-anchor="start">a surprise</text><path class="sk-l0" d="M29.1 95.4 C140.8 97.8, 250.1 97.6, 579.3 95.4 M29.8 95.9 C221.8 98.7, 414.7 98.7, 580 95.7"/><path class="sk-l2 sk-thick" d="M444.6 96.4 C447.2 95, 454.6 96.4, 458.8 87.7 C463 79.1, 465.8 44.7, 469.7 44.7 C473.6 44.7, 477.6 79.2, 482.1 87.8 C486.5 96.5, 494.3 95.2, 496.5 96.7 M443.8 95.8 C446.4 94.5, 454.3 97.5, 458.5 88.8 C462.7 80, 464.9 43.3, 468.9 43.3 C472.9 43.2, 477.8 79.6, 482.3 88.6 C486.8 97.6, 493.4 96.1, 495.7 97.3"/><text class="sk-t sk-c3 sk-b" x="470" y="122" font-size="20" text-anchor="middle">juice</text><text class="sk-t sk-b" x="14" y="164" font-size="20" text-anchor="start">announced</text><path class="sk-l0" d="M29.9 226.3 C140.5 225.8, 249.6 226.7, 580.4 225.8 M30.1 226.2 C245.7 226, 461.7 226.4, 580.3 226.3"/><path class="sk-l2 sk-thick" d="M223.1 225.3 C225.6 223.8, 233.2 226, 237.8 217.4 C242.4 208.9, 246.7 174.2, 250.8 174.2 C254.8 174.1, 258 208.6, 262.3 217.1 C266.7 225.6, 274.5 223.8, 276.9 225.2 M224.3 227 C226.7 225.5, 232.6 227, 237 218.3 C241.4 209.7, 246.3 175.4, 250.6 175.3 C254.8 175.2, 258.4 209.2, 262.7 217.5 C267 225.8, 274.1 223.5, 276.2 225.1"/><text class="sk-t sk-c1 sk-b" x="250" y="252" font-size="20" text-anchor="middle">light</text><text class="sk-t sk-c3 sk-b" x="470" y="252" font-size="20" text-anchor="middle">juice</text><text class="sk-t sk-b" x="14" y="290" font-size="20" text-anchor="start">announced, but it does not come</text><path class="sk-l0" d="M30.6 351.4 C140.2 351.7, 250.9 351.8, 579.7 352.1 M30.4 352.4 C159.5 350.2, 288.8 350.1, 579.8 352.1"/><path class="sk-l2 sk-thick" d="M223.5 352.1 C226.1 350.8, 234.3 351.9, 238.7 343.1 C243.1 334.4, 246 299.5, 250 299.7 C254 299.8, 258.3 335.6, 262.6 344.2 C266.8 352.9, 273.1 350.3, 275.4 351.6 M224.9 351.4 C227.5 350.2, 234.3 352.4, 238.4 343.9 C242.5 335.4, 245.3 300.3, 249.4 300.5 C253.5 300.7, 258.5 336.7, 263.1 345.2 C267.6 353.7, 274.8 350.6, 276.8 351.7"/><text class="sk-t sk-c1 sk-b" x="250" y="378" font-size="20" text-anchor="middle">light</text><path class="sk-lbad sk-thick" d="M440.6 351.6 C443.5 352.7, 451.4 352.8, 456.2 357.9 C461.1 363, 464.9 382.2, 469.6 382.3 C474.3 382.5, 479.5 363.9, 484.7 358.8 C489.9 353.7, 498.1 353, 500.5 351.8 M439.8 350.6 C442.6 351.9, 450.8 354.1, 455.6 359.1 C460.5 364.1, 463.9 381, 468.8 380.7 C473.7 380.4, 480.1 362, 485.3 357.2 C490.4 352.4, 497.2 353.1, 499.6 352"/><text class="sk-t sk-cbad sk-b" x="548" y="378" font-size="20" text-anchor="middle">no juice</text></svg><figcaption>The cells do not report the reward. They report a change for the better or the worse, in the reward or in what is expected next.</figcaption></figure>

That is the pattern of the TD error. Mathematics written for machines had described a part of the brain. How much more dopamine does is still a field of research.

We ran the rule on a light and a drop of juice.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_h5_surprise"></div><figcaption>The TD rule on a light that announces juice. Each row is one trial, and each bar is the surprise at one moment. The surprise starts at the juice and moves back to the light. Press "No juice" to see the bar that points down.</figcaption></figure>

## 1989: how might the animals learn it?

Christopher Watkins at Cambridge came from the other side, from the biology of behaviour. Biologists used Bellman's equation to compute what an animal *should* do. But no bird solves such equations. His thesis asks:

> "But how might the animals themselves learn optimal policies from their experience?"
>
> Christopher Watkins, [Learning from Delayed Rewards](https://www.cs.rhul.ac.uk/~chrisw/new_thesis.pdf), summary, 1989

His answer was to give a value to each *action* in a state, and not only to the state. Then the animal needs no map of the world. It looks at its actions and takes the one with the highest number.

In 1992 he and Peter Dayan [proved](https://doi.org/10.1007/BF00992698) that the numbers become right. The proof is for a table with a finite number of entries. Every pair must be tried again and again. And the steps must shrink, but not too fast: $$1, \tfrac{1}{2}, \tfrac{1}{3}, \dots$$ for the visits to one pair is a good choice.

> [!DEFINITION] Action value (Q-value)
> $$Q^{\pi}(s, a)$$ is the expected return if the agent takes action $$a$$ in state $$s$$ and then follows the policy $$\pi$$. $$Q^{*}(s, a)$$ is the same, but with the best policy afterwards. "Q" is for quality.

In our corridor, take "right" in cell 2. If the agent then moves at random, $$Q^{\pi}$$ is $$0.9 \times 0.5 = 0.45$$. If it then plays perfectly, $$Q^{*}$$ is $$0.9 \times 1 = 0.9$$. Q-learning looks for the second one.

So $$V$$ has one number for cell 2. $$Q$$ has two: one for "left" and one for "right".

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \big[\, r + \gamma \max_{a'} Q(s', a') - Q(s, a) \,\big]
$$

This is the TD update with one change. The target uses $$\max_{a'} Q(s', a')$$, the value of the best action in the next state, whatever action the agent will really take. If $$s'$$ ends the episode, nothing follows, and this term is 0. So the agent can explore at random and still learn the values of the best policy. Methods with this property are called **off-policy**.

> [!DEFINITION] Off-policy learning
> Learning about one policy (usually the best one) from actions chosen by a different policy (for example an exploring one). Q-learning is off-policy. **SARSA** (Gavin Rummery and Mahesan Niranjan, 1994) is the on-policy version: its target uses the action the agent really takes next.

<figure class="fig"><svg viewBox="0 0 720 240" role="img" aria-label="A Q-table with three rows and two columns. The cell for state 2, action right, changes from 0 to 0.225."><text class="t-title" x="10" y="22">One Q-learning update (α = 0.5, γ = 0.9)</text><text class="t-label" x="130" y="56" text-anchor="middle">left</text><text class="t-label" x="230" y="56" text-anchor="middle">right</text><text class="t-note" x="40" y="93">cell 1</text><rect class="box" x="80" y="66" width="100" height="40" rx="4"/><text class="t-note" x="130" y="91" text-anchor="middle">−0.5</text><rect class="box" x="180" y="66" width="100" height="40" rx="4"/><text class="t-note" x="230" y="91" text-anchor="middle">0</text><text class="t-note" x="40" y="137">cell 2</text><rect class="box" x="80" y="110" width="100" height="40" rx="4"/><text class="t-note" x="130" y="135" text-anchor="middle">0</text><rect class="box-on" x="180" y="110" width="100" height="40" rx="4"/><text class="t-note" x="230" y="135" text-anchor="middle">0 → 0.225</text><text class="t-note" x="40" y="181">cell 3</text><rect class="box" x="80" y="154" width="100" height="40" rx="4"/><text class="t-note" x="130" y="179" text-anchor="middle">0</text><rect class="box-1" x="180" y="154" width="100" height="40" rx="4"/><text class="t-note" x="230" y="179" text-anchor="middle">0.5</text><text class="t-muted" x="330" y="76">The agent is in cell 2, moves right, gets reward 0, lands in cell 3.</text><text class="t-note" x="330" y="104">target = r + γ · max Q(3, ·) = 0 + 0.9 × 0.5 = 0.45</text><text class="t-note" x="330" y="132">error  = target − Q(2, right) = 0.45 − 0 = 0.45</text><text class="t-note" x="330" y="160">new Q(2, right) = 0 + 0.5 × 0.45 = 0.225</text><text class="t-muted" x="330" y="196">The value 0.5 in cell 3 came from the goal one episode earlier.</text><text class="t-muted" x="330" y="216">Each update pulls reward one cell further back.</text><polyline class="edge-on" points="280,130 322,130"/><polygon class="arrow-on" points="322.0,130.0 314.0,134.0 314.0,126.0"/></svg><figcaption>A Q-table holds one number per state and action. The update moves one entry part of the way toward "reward now plus the best value next". This is the third update that changed the table in our run.</figcaption></figure>

We ran Q-learning on the corridor for 500 episodes with $$\alpha = 0.5$$ and $$\varepsilon = 0.2$$. In the first episode the agent wandered into the pit, so $$Q(1, \text{left})$$ became $$-0.5$$. In the second it reached the goal from cell 3, so $$Q(3, \text{right})$$ became 0.5. In the third, the update in the figure set $$Q(2, \text{right})$$ to 0.225.

Our step size stays at 0.5, which the proof does not cover. It works here because nothing in the corridor is random. After 500 episodes, every entry was within 0.0078 of the exact values from value iteration, and the greedy policy was "right" in every cell.

## 1992: a program teaches itself backgammon

Backgammon has dice and about $$10^{20}$$ positions. No table can hold them. At IBM, Gerald Tesauro replaced the table with a small neural network. It looked at a board and predicted the result. The program, **TD-Gammon**, played against itself and learned from the TD error after every move. (Its rule, TD(λ), also corrects somewhat older guesses each time.)

> [!DEFINITION] Self-play
> Training an agent by letting it play games against copies of itself. As the agent improves, so does its opponent. It does not always work: a player can also forget how to beat an older version.

At the start, both sides moved at random, and a game could last for thousands of steps. Nobody could be sure that anything would come of it:

> "Initially, this methodology would appear unlikely to produce any sensible learning, because random strategy is exceedingly bad"
>
> Gerald Tesauro, [Temporal Difference Learning and TD-Gammon](https://www.bkgm.com/articles/tesauro/tdl.html), 1995

Yet it learned. With the plain board as its only input, it came level with Neurogammon, his older program that had studied the moves of experts. Then he added the hand-made signs of Neurogammon to the input, and it became much stronger. Version 2.1 played 40 games against the former world champion Bill Robertie and lost by a single point.

You may read that this program had "no expert knowledge". That is true for the first experiments only. For the strong versions, a person had chosen some of the inputs. A program without any such help came 25 years later, in [Go](history-self-play-and-robots.md).

## 1992 to 2000: change the choices directly

### REINFORCE

There is a second road, without values. Think of a basketball player. When the ball goes in, the last motion becomes a little more likely. In 1992 Ronald Williams showed how to do this [with neural networks](https://doi.org/10.1007/BF00992696), and called it **REINFORCE**.

> [!DEFINITION] Policy gradient
> A method that represents the policy with parameters $$\theta$$, for example the weights of a network. It changes them by gradient ascent on the expected return, so actions that led to high returns become more likely.

$$
\nabla_{\theta} J(\theta) = \mathbb{E}_{\pi_\theta} \Big[\, \sum_{t=0}^{T-1} \gamma^t\, G_t \, \nabla_{\theta} \log \pi_{\theta}(a_t \mid s_t) \,\Big]
$$

$$J(\theta)$$ is the expected return of the policy with parameters $$\theta$$. $$\nabla_\theta$$ means "the gradient with respect to $$\theta$$": the direction in parameter space that increases a quantity fastest. $$\log \pi_\theta(a_t \mid s_t)$$ is the log-probability of the action the agent took. $$G_t$$ is the return that followed. $$\mathbb{E}_{\pi_\theta}$$ means "on average over episodes played with this policy".

The sum runs over all $$T$$ steps of an episode, so every action gets its own push. Most programs leave out the factor $$\gamma^t$$. That is simpler, but for $$\gamma$$ below 1 it is no longer the exact gradient.

Read it as an instruction. Find the direction that makes the action you took more likely, and step that way in proportion to how good the outcome was. A big return gives a big push. A return of 0 gives no push at all.

An example shows the effect: one good result with arm B lifts its chance from 0.5 to 0.525. Here is how.

Take the two slot machines again, with a policy that picks an arm by softmax over two numbers $$\theta = (\theta_A, \theta_B)$$. Both start at 0, so each arm has probability 0.5. The agent pulls B and gets a reward of 1. For softmax, the gradient of $$\log \pi(B)$$ is $$(0 - \pi(A),\; 1 - \pi(B)) = (-0.5, 0.5)$$. With a learning rate of 0.1, $$\theta$$ becomes $$(-0.05, 0.05)$$, and the probability of B becomes $$e^{0.05} / (e^{-0.05} + e^{0.05}) = 0.525$$.

### The baseline and the advantage

If every reward is positive, every try pushes its own action up, even a poor one. Only the sizes differ. That is slow and noisy. So subtract a **baseline** $$b$$, such as the average reward so far, and use $$G_t - b$$. Williams showed that the gradient stays correct on average. There is one condition: $$b$$ must not depend on the action that was just taken.

With $$b = 0.5$$, the pull of B with reward 1 now gives a push of $$0.5$$ in place of 1, and $$\pi(B)$$ moves to 0.5125. A pull of A with reward 0 gives $$0 - 0.5 = -0.5$$: A becomes less likely, and B rises to the same 0.5125. A bad result now teaches as much as a good one. In our 500 simulated runs, $$b$$ was not fixed: it started at 0 and followed the average reward. It cut the variance of the gradient estimate for B from 0.1140 to 0.0711. (That is over the first 50 pulls, before the learning rate.) Both versions ended with a probability for B of about 0.93 (0.929 and 0.934).

A good baseline is the critic's own opinion, $$V(s)$$. What remains is the **advantage**:

> [!DEFINITION] Advantage
> $$A^{\pi}(s, a) = Q^{\pi}(s, a) - V^{\pi}(s)$$: how much better action $$a$$ is than the average action in state $$s$$. A positive advantage means "better than usual". It is the signal that almost every modern policy method uses.

A **critic** can estimate the advantage from a single step, with the TD error from before.

$$
A(s, a) \approx r + \gamma\, V(s') - V(s)
$$

Say the critic believes $$V(s) = 0.5$$ and $$V(s') = 0.81$$, and the step gave reward 0. The estimate of the advantage is $$0 + 0.9 \times 0.81 - 0.5 = 0.229$$: this action was a bit better than the critic expected, so the actor makes it more likely. The actor learns the policy, and the critic learns the values that judge it. That is the design of 1983 again.

In 1999 Sutton, David McAllester, Satinder Singh and Yishay Mansour [gave it a theory](https://proceedings.neurips.cc/paper_files/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf). Their **policy gradient theorem** says that the return $$G_t$$ may be replaced by the action value $$Q^{\pi}(s, a)$$. Under strict conditions this stays correct when the critic is only an approximation. A large network does not meet them, so in practice there is some error.

## What came of it, and what may come next

In 1998 Sutton and Barto put these ideas in a textbook, and a second edition followed in 2018. On 5 March 2025 they were named the winners of the [2024 Turing Award](https://awards.acm.org/about/2024-turing), often called the Nobel Prize of computing. The reason given was "developing the conceptual and algorithmic foundations of reinforcement learning".

<figure class="narrow"><img src="/img/writings/history/img-sutton.jpg" alt="Richard Sutton speaking, with grey hair and a beard" loading="lazy" /><figcaption>Richard Sutton in 2016. Photo: Steve Jurvetson, CC BY 2.0, via Wikimedia Commons.</figcaption></figure>

The advantage and the critic are still used when language models learn from rewards. One question from 1992 stayed open for twenty years. TD-Gammon worked with a neural network, and many other tries did not. Was it luck, or the dice of backgammon? The next page has part of the answer.

> [!NOTE] A thought
> Three roads met here: an odd theory of the brain, the biology of behaviour, and the mathematics of control. Klopf's question started the work, although the answer became something else. We take from this that an odd question can be worth more than its first answer.

> [!TAKEAWAYS]
> - TD learning corrects each guess with the next one. The surprise, $$r + \gamma V(s') - V(s)$$, is the signal.
> - Dopamine cells in monkeys fire in a pattern like this surprise.
> - Q-learning gives a value to each action, so no model of the world is needed.
> - Policy gradients make good actions more likely directly. A baseline or a critic makes the signal less noisy.

## Check yourself

<details><summary>The critic says V(s) = 0.8. The step gives reward 0 and leads to a state with V = 0.5, and γ = 0.9. Was it a good step?</summary>

No. The TD error is $$0 + 0.9 \times 0.5 - 0.8 = -0.35$$. It went worse than expected, so the actor makes this action less likely.

</details>

<details><summary>A reward comes exactly as expected, and the next state is as good as expected. What does TD learning change?</summary>

Nothing. The TD error is 0. The dopamine cells in the experiment also gave no extra burst for a juice that was announced.

</details>

<details><summary>You get no reward in a step. Can the TD error still be positive?</summary>

Yes, if the new state is better than you expected. In the corridor, the step from cell 2 to cell 3 gave no reward, but the TD error was 0.45.

</details>

<details><summary>Why can Q-learning act without a model of the world?</summary>

It stores a number for each action in each state. To act, it compares those numbers. It does not need to predict where an action leads.

</details>

<details><summary>What is wrong with "TD-Gammon had no expert knowledge"?</summary>

The first version with the plain board had none, and it came level with Neurogammon. The versions that played near the level of champions also used inputs that a person had designed.

</details>

Next: [Pixels and Small Steps](history-deep-reinforcement-learning.md) tells how a small company in London made these methods work with deep networks. It began with an old games console.

