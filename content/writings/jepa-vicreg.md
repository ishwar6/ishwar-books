---
title: "VICReg and Barlow Twins: Three Terms Against Collapse"
description: "Variance, invariance, covariance: the VICReg loss worked out by hand on four points, its relative Barlow Twins, and what neither of them can see."
date: 2027-01-02
tags: [jepa, self-supervised-learning, maths]
series: "JEPA, From the Ground Up"
motif: blocks
accent: "#4fd1a1"
series_part: 9
---

Eight reporters go to many football matches. Each one sends **one number** per match, twice, from two different seats. You pay for two things. The numbers from the two seats must agree, and they must change from match to match. What do you get? Eight times the number of goals.

So you add a third rule: no copying. Now one reports the goals, one the fouls and one the rain, and you learn something.

The eight numbers of an embedding behave just like the reporters. We trained our toy network without the third rule, and all eight numbers told nearly the same story: their effective rank was **1.16 of 8**. With the third rule it was 5.15.

VICReg is these three rules as a loss. It has no negatives, no slow copy and no predictor. You can work out every term by hand, and that is what we do here.

> [!TIP] The whole idea in one minute
> - **Invariance:** two looks at the same thing get nearly the same embedding.
> - **Variance:** each number must keep a standard deviation of at least 1 over the batch. This forbids the point.
> - **Covariance:** two different numbers must not move together. This forbids the line.
> - **Barlow Twins** puts the same wish into one matrix: the correlation between the looks should be the identity matrix.
> - The blind spot: all this looks at pairs of numbers, and only at straight-line relations. A copy in disguise can pass the test.

<figure class="fig sketch"><svg viewBox="0 0 600 348" role="img" aria-label="The three terms of VICReg as three pictures. Invariance pulls the two looks of each ball together. Variance pushes the cloud out to a spread of 1. Covariance turns a tilted line into a round cloud."><text class="sk-t sk-b" x="104" y="32" font-size="22" text-anchor="middle">invariance</text><path class="sk-f0" d="M30 52L178 52Q190 52 190 64L190 220Q190 232 178 232L30 232Q18 232 18 220L18 64Q18 52 30 52Z"/><path class="sk-l0" d="M27.8 50.6 C61.5 53.3, 89.3 53, 176.3 50.6 M29.4 51.8 C80.7 53.6, 134.1 53.6, 177.9 51.2 M178 52 C185.1 50.6, 189.7 55.7, 190.5 65.7 M178.7 52.6 C188.4 51.5, 190.5 55.7, 190.7 66.2 M190 65.9 C191.3 114, 191.9 160.4, 189.6 222 M189.3 64.1 C187.8 106.4, 189.1 147, 190.4 220.9 M190 220 C188.6 227.7, 185.1 231.9, 176.7 234.2 M191.3 220.6 C188.9 226.7, 183.5 233, 175.7 229.7 M178.2 231.5 C125 233.9, 68.4 232.2, 32.2 233.3 M177 233 C142.6 231.4, 105.9 231.8, 31 231.8 M30 232 C23.6 233.8, 20 227.5, 16.3 218.6 M31.5 230.3 C22.5 234.1, 17 229.1, 20.3 221.2 M17.6 221.7 C20 166.5, 19.6 118.3, 18.4 65.3 M17.5 218.9 C16.3 161.5, 16.8 104.8, 18.3 64.6 M18 64 C18.7 57.7, 22.5 50.4, 31.3 50 M18.8 65.6 C19.5 55.3, 22.8 52.8, 31.6 53.7 M30 52 C30 52, 30 52, 30 52 M30 52 C30 52, 30 52, 30 52"/><text class="sk-t" x="104" y="264" font-size="20" text-anchor="middle">pairs meet</text><circle class="sk-f1" cx="44" cy="92" r="9"/><path class="sk-l1" d="M48.7 83.9 C50.3 84.8, 50.9 87.4, 51.6 89 C52.3 90.7, 53.3 92, 52.9 93.8 C52.5 95.5, 51 98.2, 49.1 99.5 C47.3 100.8, 44 101.9, 42 101.7 C40 101.4, 38.2 99.4, 37.2 97.9 C36.3 96.5, 36.7 94.7, 36.6 92.9 C36.4 91, 35.3 88.4, 36.1 86.9 C36.9 85.4, 39.2 84.2, 41.3 84 C43.4 83.7, 47.3 84.7, 48.9 85.3 C50.4 85.8, 50.4 87.1, 50.5 87.3 M45.8 83.7 C47.4 84.2, 48.8 86.5, 50.2 88.1 C51.5 89.7, 54.3 91.9, 54 93.4 C53.7 95, 49.8 96.3, 48.3 97.5 C46.7 98.7, 46.3 100.8, 44.8 100.9 C43.2 100.9, 40.5 99.1, 39.2 97.8 C38 96.4, 37.6 94.6, 37.2 92.7 C36.8 90.7, 36.1 87.7, 36.7 86.3 C37.4 84.8, 39.5 84.4, 41.2 83.9 C42.8 83.5, 45.9 84.2, 46.7 83.8 C47.4 83.5, 45.8 81.9, 45.5 81.9"/><circle class="sk-f3" cx="90" cy="80" r="9"/><path class="sk-l3" d="M91 71.1 C92.7 71.5, 95.6 72.4, 97 73.9 C98.5 75.4, 99.6 78, 99.5 80 C99.4 82.1, 97.6 84.7, 96.3 86.2 C95 87.7, 93.7 88.7, 91.8 89.1 C89.9 89.5, 86.5 89.7, 84.9 88.8 C83.3 88, 82.5 85.8, 82.2 83.9 C81.9 82, 82.3 79.4, 82.9 77.4 C83.5 75.4, 83.9 73, 85.7 72 C87.5 71, 92.2 71.5, 93.7 71.4 C95.2 71.3, 95 71.1, 94.8 71.4 M92.6 72 C94.5 72.6, 96.4 73.8, 97.5 75.1 C98.5 76.5, 99.1 78.3, 98.8 80.1 C98.5 82, 97 84.9, 95.7 86.1 C94.4 87.4, 92.7 87.3, 91.2 87.7 C89.7 88.1, 87.9 89.3, 86.7 88.7 C85.4 88.2, 84.7 86.4, 83.6 84.7 C82.5 82.9, 80.3 80.1, 80.3 78.2 C80.4 76.2, 82.1 74, 84.1 72.8 C86.1 71.7, 91.1 71.3, 92.3 71.3 C93.6 71.2, 91.7 72.6, 91.5 72.4"/><path class="sk-l2" d="M52.9 91.7 C55.5 92.2, 59 90.3, 64.6 87.4 M54.4 91.7 C56.1 90.2, 59 89.1, 65.4 86.4"/><path class="sk-l2" d="M66.6 85.5 C64.9 88.5, 64 90.8, 58.7 97.1 M66.3 86.4 C64.6 89, 63.1 91.5, 58.9 97.1"/><path class="sk-l2" d="M66.1 86.6 C62.7 85.7, 60.5 86, 53.2 84.5 M65.7 86.1 C62.8 86.1, 59.4 85.5, 53.1 85"/><path class="sk-l2" d="M79.4 80.4 C77.6 80.7, 76 83.5, 70.2 86.8 M79.7 79.6 C76.7 82, 73.2 82.7, 69.3 85.9"/><path class="sk-l2" d="M68.2 85.8 C71 83.1, 71 82.2, 75.1 74.6 M69 86.3 C70.6 82.8, 73 79.5, 75.9 74.6"/><path class="sk-l2" d="M69.3 85.4 C71.3 86.8, 74 85.5, 82 87.3 M69.1 86 C73.4 86.2, 77 86.2, 81.7 86.3"/><circle class="sk-f1" cx="124" cy="162" r="9"/><path class="sk-l1" d="M127.8 152.9 C129.5 153.4, 131.4 156.3, 132.3 158 C133.1 159.8, 133.3 161.2, 132.8 163.2 C132.2 165.1, 130.7 168.4, 129.1 169.7 C127.4 171, 124.6 171, 122.8 170.9 C121 170.8, 119.3 170.3, 118.3 169 C117.2 167.6, 117 164.8, 116.6 162.9 C116.1 160.9, 115 158.5, 115.8 157 C116.5 155.6, 119 154.9, 121 154.3 C123 153.7, 126.3 153, 127.7 153.4 C129.1 153.7, 129.3 156.1, 129.2 156.4 M124.6 152.4 C126.3 152.5, 128 154.7, 129.5 156 C131.1 157.2, 133.8 158.1, 133.9 159.8 C133.9 161.5, 131.2 164.1, 129.8 166 C128.4 168, 127.2 171.1, 125.5 171.6 C123.9 172, 121 169.8, 119.7 168.7 C118.4 167.6, 118.6 166.6, 117.7 164.9 C116.9 163.3, 114.5 160.4, 114.6 158.6 C114.6 156.8, 116.7 155.1, 118.1 154.1 C119.5 153.1, 122.1 153, 123.1 152.7 C124.1 152.3, 124.2 151.5, 124.2 151.9"/><circle class="sk-f3" cx="166" cy="182" r="9"/><path class="sk-l3" d="M166.1 172.3 C167.8 172.3, 169.8 173.5, 171.3 175.1 C172.8 176.6, 175 179.3, 175.2 181.5 C175.3 183.7, 173.2 186.9, 172.1 188.3 C171 189.8, 170.3 189.9, 168.6 190.1 C166.9 190.3, 163.8 190.2, 162.1 189.5 C160.4 188.7, 159 187.4, 158.4 185.8 C157.8 184.1, 158.2 181.4, 158.7 179.5 C159.2 177.6, 160.1 175.7, 161.4 174.4 C162.7 173.2, 165.5 172.3, 166.4 172.2 C167.4 172.2, 167.2 173.7, 167.2 174 M164.1 173 C165.4 172.7, 167.5 174.4, 169.2 175.3 C171 176.2, 173.8 176.7, 174.4 178.6 C175 180.4, 173.5 184.5, 172.9 186.4 C172.4 188.4, 172.8 189.2, 171.2 190 C169.6 190.9, 165.1 191.6, 163.3 191.4 C161.5 191.2, 161.4 190.3, 160.4 188.8 C159.5 187.3, 157.8 184.8, 157.8 182.6 C157.8 180.3, 159.4 176.9, 160.5 175.2 C161.7 173.6, 163.8 172.5, 164.7 172.5 C165.7 172.4, 166 174.5, 166.1 174.8"/><path class="sk-l2" d="M135.1 161.5 C136.2 163.1, 137.9 165, 143.8 172.8 M133.5 161.8 C138.7 165.5, 142.2 169.1, 144.4 172.4"/><path class="sk-l2" d="M144.1 171.3 C142.2 170.6, 139.5 170.4, 131.7 168.6 M143.9 171.6 C141.5 171.2, 138.7 171, 131.8 169"/><path class="sk-l2" d="M143.7 172.5 C143.2 169.9, 142.2 166.7, 140.1 160.1 M144 172.1 C143.2 168.8, 142.8 166.2, 140.6 159.4"/><path class="sk-l2" d="M154.5 182.2 C155.1 180.3, 152.5 177.8, 146.5 172.2 M156.3 181.7 C153.3 178.7, 151.5 176.3, 146.9 171.9"/><path class="sk-l2" d="M147.3 171.7 C149.1 172.6, 152.7 173.5, 159.6 175.3 M147.3 172.3 C150.6 173.3, 154.1 174.1, 159.5 175.6"/><path class="sk-l2" d="M146.9 171.3 C147.8 174.1, 147.7 177.2, 150.2 185.2 M146.6 172 C147.8 176, 148.5 179.3, 149.7 184.5"/><circle class="sk-f1" cx="48" cy="192" r="9"/><path class="sk-l1" d="M50.9 184.1 C52.7 184.3, 53.7 185.7, 54.6 187.1 C55.6 188.6, 56.8 190.9, 56.6 192.6 C56.3 194.4, 54.5 196.5, 53 197.7 C51.5 198.9, 49.2 200, 47.6 200 C46 200, 44.5 198.9, 43.4 197.7 C42.2 196.5, 41.3 194.5, 40.6 192.8 C40 191, 38.8 188.5, 39.5 187.1 C40.1 185.8, 42.9 185.1, 44.7 184.6 C46.6 184.1, 49.4 184.1, 50.6 184.1 C51.8 184, 51.7 184.2, 51.9 184.2 M47.5 184.9 C49 184.6, 50.9 183.5, 52.5 184.3 C54.2 185.1, 56.9 188, 57.3 189.7 C57.7 191.4, 55.6 192.9, 55 194.4 C54.3 195.8, 54.7 197.7, 53.5 198.5 C52.3 199.3, 49.6 199.5, 47.8 199.2 C46 198.9, 44 198.3, 42.7 196.9 C41.4 195.5, 40.2 192.4, 40.2 190.9 C40.2 189.4, 41.5 189.3, 42.6 187.8 C43.7 186.3, 46.1 182.9, 46.8 182 C47.5 181.1, 47 182.1, 46.8 182.5"/><circle class="sk-f3" cx="92" cy="206" r="9"/><path class="sk-l3" d="M93.3 197.8 C95.1 197.8, 96.5 199.3, 97.7 200.5 C99 201.7, 100.4 203.4, 100.8 205.1 C101.2 206.7, 101 208.6, 100.1 210.3 C99.2 212, 97.2 214.6, 95.4 215.3 C93.6 215.9, 91 215.2, 89.3 214.2 C87.5 213.3, 85.4 211.3, 84.6 209.6 C83.9 207.8, 84.1 205.4, 84.6 203.6 C85 201.8, 85.9 199.9, 87.2 198.9 C88.6 197.9, 91.5 197.9, 92.7 197.7 C93.9 197.4, 94.3 197.3, 94.5 197.3 M88.9 196.6 C90.6 195.9, 92.3 197, 94.1 197.9 C95.8 198.9, 98.5 200.8, 99.5 202.6 C100.4 204.4, 100.1 206.8, 99.8 208.7 C99.5 210.6, 98.7 212.9, 97.7 214 C96.6 215.1, 95.1 216, 93.4 215.5 C91.8 215, 89.5 212.3, 87.7 211.2 C85.9 210.1, 83.1 210.2, 82.5 208.9 C81.9 207.5, 82.7 204.8, 84 203.2 C85.3 201.6, 89.3 200, 90.5 199.4 C91.6 198.8, 90.9 199.5, 90.8 199.6"/><path class="sk-l2" d="M58.2 191.3 C61.4 193.5, 61.9 195.5, 70 199.1 M58.1 191.9 C62.1 194.6, 65.2 196.5, 68.9 199.4"/><path class="sk-l2" d="M68.7 198.2 C66.2 198.7, 64.1 199.3, 55.4 198.1 M69.2 198.7 C64.1 198.8, 59.3 199, 56.1 198.8"/><path class="sk-l2" d="M68.2 199.4 C68.3 196.1, 66 195, 63.1 187.7 M69.3 199.2 C66.4 194.2, 64.1 189.6, 63.5 187.4"/><path class="sk-l2" d="M82.6 206 C79.2 205.7, 77.8 204.4, 72.7 198.6 M81.5 205.8 C80.4 204.3, 78 202.4, 71.4 198.9"/><path class="sk-l2" d="M71.9 198.6 C74.8 199.6, 77.7 198.7, 84.3 200.6 M71.8 199.4 C75.2 199, 78.1 199.6, 84.8 199.7"/><path class="sk-l2" d="M71.4 199.7 C72.3 201.4, 73.6 203.1, 77 210.9 M72 199.1 C73.3 201.8, 75.1 205.1, 77.3 210.6"/><text class="sk-t sk-b" x="300" y="32" font-size="22" text-anchor="middle">variance</text><path class="sk-f0" d="M226 52L374 52Q386 52 386 64L386 220Q386 232 374 232L226 232Q214 232 214 220L214 64Q214 52 226 52Z"/><path class="sk-l0" d="M227.6 52.9 C255.4 52.1, 285.3 51.5, 374.7 50.4 M226.3 51.4 C266.9 49.4, 309.6 51.3, 374.5 51 M374 52 C382.7 51.1, 383.8 57.3, 387.3 64.5 M375.5 51.2 C379.7 54.2, 383.7 56.2, 387.9 62.1 M384.8 62.9 C384.5 119, 385.4 174, 384.6 221.4 M385.9 64.1 C384.3 108.8, 385.7 152, 385.4 220.7 M386 220 C386.4 226.8, 383 233.7, 375.8 232.9 M383.9 220.7 C388.5 226.7, 383.3 229.9, 376 232.6 M375 231.3 C320.2 233.3, 267.9 231.7, 228.1 232.4 M373 232.7 C327.8 232.1, 282.7 232.3, 225 232.8 M226 232 C219.9 233.8, 215.3 226.1, 213.6 218.9 M225.6 232.1 C219.2 229.6, 216.2 229.1, 216.2 217.8 M214.8 220.5 C210.7 162.6, 213.9 102.5, 215.1 64.6 M213.7 219.2 C212.7 169.6, 214.3 119.7, 214.6 64.3 M214 64 C211.9 54, 217.7 50.5, 227.2 53.7 M212.3 65.4 C211.9 56.1, 217 53.3, 228.4 52.3 M226 52 C226 52, 226 52, 226 52 M226 52 C226 52, 226 52, 226 52"/><text class="sk-t" x="300" y="264" font-size="20" text-anchor="middle">spread at least 1</text><circle class="sk-f1" cx="291" cy="133" r="6.5"/><path class="sk-l1" d="M291.5 125.7 C292.8 125.8, 294.8 127.1, 295.7 128.2 C296.6 129.2, 296.9 130.6, 297 132 C297.2 133.4, 297.2 135.4, 296.7 136.7 C296.3 138, 295.3 139.1, 294.2 139.7 C293.1 140.3, 291.5 140.7, 290.1 140.4 C288.8 140, 286.6 138.8, 285.9 137.6 C285.2 136.4, 285.5 134.7, 285.8 133 C286.1 131.4, 286.7 128.8, 287.6 127.6 C288.6 126.3, 290.4 125.5, 291.4 125.4 C292.4 125.4, 293.6 126.9, 293.6 127.3 M294.7 128 C295.9 128.6, 296.1 128.9, 296.5 130.1 C296.8 131.2, 297.2 132.9, 296.8 134.6 C296.3 136.3, 295 139.6, 293.7 140.3 C292.4 141, 290.2 139.3, 289 139 C287.8 138.7, 287.1 139.5, 286.6 138.4 C286.1 137.2, 285.8 133.9, 285.9 132 C286 130.1, 286.2 127.9, 287.1 127.1 C288 126.2, 290.1 126.7, 291.3 126.8 C292.4 126.9, 293.5 127.8, 293.8 127.7 C294.1 127.5, 292.9 125.8, 292.9 125.7"/><circle class="sk-f1" cx="309" cy="135" r="6.5"/><path class="sk-l1" d="M306.4 128.1 C307.5 127.4, 309.3 127.8, 310.6 128.3 C312 128.7, 314 129.3, 314.6 130.8 C315.3 132.3, 315 135.7, 314.7 137.3 C314.4 138.8, 313.7 139.4, 312.9 140.2 C312.1 140.9, 311.1 141.9, 309.7 141.7 C308.2 141.6, 305.2 140.1, 304.2 139.3 C303.2 138.6, 303.8 138.3, 303.6 137.1 C303.4 136, 302.4 134, 302.9 132.4 C303.5 130.8, 305.8 128.3, 306.6 127.6 C307.5 126.9, 307.8 128.2, 307.9 128.3 M310.6 130.1 C311.5 130.4, 312.4 130.4, 312.9 131.3 C313.4 132.3, 313.8 134.3, 313.8 135.8 C313.8 137.3, 313.6 138.8, 313 140.1 C312.4 141.4, 311.6 143.4, 310.4 143.4 C309.1 143.4, 306.6 140.9, 305.6 140 C304.5 139, 304.5 138.9, 304 137.6 C303.5 136.4, 302.2 133.8, 302.7 132.4 C303.1 131, 304.9 129.8, 306.4 129.2 C308 128.7, 311.1 128.9, 311.9 129 C312.7 129.1, 311.2 129.8, 311.3 130.1"/><circle class="sk-f1" cx="293" cy="151" r="6.5"/><path class="sk-l1" d="M296 144.6 C297.1 145.3, 298.2 147.9, 298.8 149.3 C299.3 150.7, 300 151.9, 299.4 153.1 C298.8 154.2, 296.7 155.3, 295.3 156 C294 156.7, 292.5 157.3, 291.4 157.1 C290.3 156.9, 289.7 155.6, 289 154.6 C288.4 153.5, 287.5 152.4, 287.5 151 C287.4 149.5, 287.8 147, 288.5 145.9 C289.2 144.8, 290.1 144.6, 291.5 144.3 C292.9 144.1, 296.4 144.3, 297 144.4 C297.7 144.5, 295.7 144.7, 295.3 144.8 M292.5 143.2 C293.6 143.1, 297.2 145.4, 298.4 146.7 C299.7 148, 300 149.2, 299.9 150.9 C299.9 152.6, 299.1 155.8, 298.2 157 C297.2 158.3, 295.7 158.5, 294.4 158.3 C293.2 158, 291.7 156.2, 290.7 155.5 C289.7 154.8, 288.7 155.1, 288.2 154 C287.7 152.8, 287.2 150, 287.7 148.7 C288.1 147.3, 290.2 146.6, 291 145.9 C291.8 145.2, 291.9 144.6, 292.7 144.5 C293.4 144.4, 295.5 145.3, 295.6 145.3"/><circle class="sk-f1" cx="310" cy="151" r="6.5"/><path class="sk-l1" d="M312.2 144.8 C313.7 145, 314.8 146, 315.6 147.2 C316.3 148.4, 317 150.7, 316.9 152 C316.8 153.2, 316.1 153.7, 315.2 154.7 C314.3 155.7, 312.9 157.7, 311.5 158 C310.2 158.3, 308.4 157.2, 307.2 156.4 C305.9 155.6, 304.4 154.5, 304 153.1 C303.5 151.7, 303.8 149.4, 304.4 148 C305 146.6, 305.9 145.2, 307.4 144.7 C308.9 144.2, 312.1 144.8, 313.4 144.9 C314.6 145, 315 145.3, 314.7 145.4 M310.6 144.4 C312 144.5, 312.7 145.7, 313.6 146.7 C314.4 147.7, 315.2 148.8, 315.6 150.1 C316 151.3, 316.9 153.1, 316.2 154.2 C315.5 155.2, 312.6 155.8, 311.4 156.3 C310.2 156.9, 309.8 157.8, 308.9 157.4 C307.9 157, 306.7 155.3, 305.6 153.9 C304.6 152.5, 302.6 150.2, 302.6 149.1 C302.5 148, 304.2 148, 305.3 147.3 C306.5 146.6, 309 145.2, 309.7 144.9 C310.4 144.6, 309.5 145.6, 309.7 145.5"/><path class="sk-l2 sk-thick" d="M277.7 119.6 C270.9 111.1, 262.3 104.5, 238.5 80.4 M278 119.8 C263.7 105.3, 247.7 89.3, 240.6 81.8"/><path class="sk-l2" d="M239.4 81.5 C243.2 81.9, 245.3 83.3, 252.6 85.5 M240.1 81.6 C242.6 82.7, 245.5 83.5, 253 85"/><path class="sk-l2" d="M240.6 82.6 C240.4 85.1, 240.5 87.3, 243.5 94.3 M240.3 82.1 C240.3 84.8, 241.1 87.7, 242.9 94.4"/><path class="sk-l2 sk-thick" d="M322.3 120.6 C331 113.4, 336.9 106.1, 358.1 83.9 M321 119.5 C332.4 109.7, 341.9 101.4, 359.8 81"/><path class="sk-l2" d="M359.7 81.8 C358.9 84.4, 359.1 87.5, 356.7 94.6 M359.8 82.3 C359.2 85.2, 358.2 88.9, 356.9 95"/><path class="sk-l2" d="M359.2 81.4 C357.7 82.1, 354.4 83.7, 347.6 84.5 M359.9 82 C356 82.5, 352.7 83.5, 347.6 85.4"/><path class="sk-l2 sk-thick" d="M278.9 165.6 C268.6 169.8, 262.8 181.3, 242.1 203 M278.1 163.3 C267 177.5, 253.6 189, 238.9 202.4"/><path class="sk-l2" d="M239.9 202.2 C240.6 199.9, 241.7 197.7, 242.8 189.1 M240.2 202.3 C241.1 198, 242.4 193.3, 242.9 189.4"/><path class="sk-l2" d="M239.4 201.8 C243.1 201.6, 244.6 200.1, 252.7 199.5 M240.3 202 C244.5 201.2, 249.1 200.2, 252.6 198.8"/><path class="sk-l2 sk-thick" d="M323.6 162.2 C329.2 170.9, 337.9 177.3, 361.6 202.1 M321.1 163.1 C335.9 178.6, 352.4 192.9, 360.3 201.6"/><path class="sk-l2" d="M360.1 202.5 C357.8 200.8, 355.6 200.2, 346.9 198.3 M359.8 202.2 C357.7 201.5, 354.9 200.5, 347.7 198.6"/><path class="sk-l2" d="M359.7 202.1 C358.9 200.2, 358.5 196.6, 356.8 189.7 M359.9 201.9 C359.3 199.2, 358.3 196.6, 356.5 189"/><text class="sk-t sk-b" x="496" y="32" font-size="22" text-anchor="middle">covariance</text><path class="sk-f0" d="M422 52L570 52Q582 52 582 64L582 220Q582 232 570 232L422 232Q410 232 410 220L410 64Q410 52 422 52Z"/><path class="sk-l0" d="M419.8 51.2 C452 53.2, 481.9 51.3, 571.2 51.1 M422.2 53.1 C457.9 53.5, 495.1 53.6, 569.5 53 M570 52 C576.2 51.2, 580.1 58, 581.1 62.6 M570.3 51.7 C579.8 53.3, 580.5 53.6, 581.5 64.2 M581.7 64 C582.3 119.8, 582.1 177.4, 583.7 221 M581.2 64.8 C583.5 108.7, 583.7 150.3, 582.4 219.6 M582 220 C581.3 230, 575.8 231.2, 569.5 234.1 M582 220.1 C584.4 228.9, 575.7 234.2, 568.8 230.9 M571.1 233 C515.7 233.1, 462.7 234.3, 424 232 M569.6 232.5 C527.1 231.6, 482.1 232.2, 422.2 232.8 M422 232 C411.9 231.6, 410.9 228.9, 411.5 219 M423.7 233.3 C412.4 231.4, 407.9 225.6, 410.9 218.1 M411.3 218.6 C410.9 170.4, 408 118.9, 408.7 64.3 M410.9 218.9 C408.7 158.2, 410 98, 409.9 63.7 M410 64 C410.5 54.6, 413.4 53.8, 422.2 50.9 M411.2 62.1 C410.5 56.2, 414.6 52.8, 422.8 54 M422 52 C422 52, 422 52, 422 52 M422 52 C422 52, 422 52, 422 52"/><text class="sk-t" x="496" y="264" font-size="20" text-anchor="middle">no copies</text><circle class="sk-f1" cx="440" cy="198" r="7"/><path class="sk-l1" d="M437.9 191.7 C439.1 191.1, 439.3 192, 440.4 192.2 C441.5 192.5, 443.7 192.2, 444.8 193.3 C446 194.4, 447.2 197.1, 447.3 198.8 C447.3 200.5, 446.3 202.7, 445.2 203.6 C444.1 204.4, 442.2 204, 440.6 204 C439 204, 436.7 204.5, 435.7 203.8 C434.6 203.1, 434.7 201.2, 434.4 199.9 C434.1 198.6, 433.3 197.5, 433.8 195.9 C434.2 194.4, 436.2 191.6, 437.1 190.8 C438 190, 439.1 191, 439.2 191.2 M440.4 190.3 C441.9 190, 442.6 189.7, 443.4 190.7 C444.1 191.6, 444.3 194.2, 444.8 195.9 C445.4 197.7, 447 199.7, 446.6 201.2 C446.1 202.7, 443.1 204.5, 442 205.1 C440.9 205.6, 441 205.4, 439.9 204.7 C438.9 204.1, 436.7 202, 435.5 201 C434.3 200.1, 432.9 200, 432.8 199 C432.8 197.9, 434.2 195.9, 435.4 194.9 C436.6 193.9, 439.2 193.1, 440.1 192.8 C441 192.4, 441 192.9, 440.7 193"/><circle class="sk-f1" cx="462" cy="176" r="7"/><path class="sk-l1" d="M463.8 169.3 C465.1 169.8, 466.6 171, 467.4 172.4 C468.1 173.7, 468.6 175.8, 468.4 177.4 C468.3 179, 467.6 181.1, 466.4 182.1 C465.3 183.1, 463.2 183.4, 461.6 183.3 C460.1 183.3, 458.3 182.8, 457.4 181.8 C456.4 180.9, 456.1 179.4, 456 177.8 C455.9 176.3, 455.9 174.1, 456.6 172.7 C457.3 171.2, 458.8 169.8, 460 169.2 C461.3 168.6, 463.2 169.1, 464.2 169.2 C465.2 169.4, 465.9 169.7, 466 170 M460.2 169.2 C461.2 168.5, 461.8 167.8, 463.2 168.4 C464.6 169.1, 467.4 171.7, 468.5 173.1 C469.5 174.4, 469.6 175.2, 469.3 176.5 C469.1 177.9, 468.2 180.6, 467.2 181.4 C466.2 182.3, 464.8 181.6, 463.3 181.7 C461.8 181.9, 459.4 183.2, 458.2 182.4 C457.1 181.7, 456.9 179.2, 456.4 177.3 C455.8 175.3, 454.5 171.8, 454.9 170.7 C455.3 169.6, 458 170.8, 458.8 170.8 C459.6 170.8, 459.4 170.9, 459.6 170.7"/><circle class="sk-f1" cx="484" cy="154" r="7"/><path class="sk-l1" d="M484.7 147.1 C486 147, 487.8 147.1, 488.8 148 C489.8 148.8, 490.6 150.6, 490.7 152.1 C490.7 153.6, 489.6 155.5, 489 156.9 C488.4 158.3, 488.3 159.9, 486.9 160.4 C485.5 160.9, 482.3 160.3, 480.8 159.9 C479.3 159.5, 478.3 159.4, 477.8 158.2 C477.3 157, 477.2 154.1, 477.7 152.7 C478.2 151.2, 479.7 150.5, 481 149.5 C482.3 148.5, 485.1 146.7, 485.7 146.6 C486.3 146.4, 484.9 148.1, 484.6 148.4 M480 148.2 C481.2 147.2, 484.9 146, 486.3 146.3 C487.8 146.7, 487.7 148.8, 488.6 150.3 C489.6 151.8, 491.9 153.9, 491.9 155.1 C492 156.3, 490.5 156.5, 489.1 157.6 C487.6 158.8, 484.7 161.4, 483.4 161.8 C482 162.3, 482.2 161.4, 481.1 160.4 C480 159.4, 477.3 157.4, 476.8 155.6 C476.2 153.9, 477.2 151.1, 477.9 150 C478.6 148.9, 480.1 149.2, 480.8 149 C481.5 148.8, 481.7 148.5, 481.9 148.7"/><circle class="sk-f1" cx="508" cy="130" r="7"/><path class="sk-l1" d="M505.4 123.4 C507 122.9, 510.4 123.5, 511.9 124.1 C513.4 124.7, 513.8 125.8, 514.4 127 C514.9 128.2, 515.8 130.1, 515.3 131.5 C514.9 132.8, 513.3 134, 511.8 135 C510.3 136, 507.6 137.8, 506.4 137.6 C505.1 137.5, 505.2 135.2, 504.3 134.1 C503.5 132.9, 501.7 132.2, 501.3 130.8 C500.9 129.5, 500.8 127.4, 502.1 126 C503.4 124.7, 508.1 122.9, 509.4 122.6 C510.7 122.4, 510 124.1, 509.7 124.4 M512.1 124.9 C513 125.5, 513.1 125.3, 513.7 126.6 C514.3 127.9, 516.3 131.3, 515.7 132.7 C515.1 134.1, 511.6 134.1, 510.1 134.9 C508.6 135.8, 507.8 138.1, 506.5 138.1 C505.2 138, 502.8 135.8, 502 134.5 C501.3 133.2, 501.9 131.9, 502.1 130.2 C502.3 128.6, 502.3 126, 503.3 124.7 C504.2 123.3, 506.5 122.1, 507.9 122.2 C509.4 122.2, 511.5 124.5, 511.8 124.8 C512.1 125.2, 510.1 124.3, 509.8 124.3"/><circle class="sk-f1" cx="530" cy="108" r="7"/><path class="sk-l1" d="M526.5 102.2 C527.5 101.3, 529.1 100.3, 530.6 100.6 C532.1 100.9, 534.5 102.9, 535.6 104.1 C536.7 105.3, 537.2 106.4, 537 107.9 C536.7 109.4, 535.1 112.2, 534.3 113.3 C533.6 114.4, 533.5 114.5, 532.3 114.6 C531 114.7, 528.4 114.4, 527 113.8 C525.5 113.2, 524 112.5, 523.4 111 C522.9 109.5, 523 106.6, 523.8 104.9 C524.6 103.3, 527.3 101.7, 528.2 101.1 C529.2 100.5, 529.8 101.1, 529.6 101.4 M532 99.7 C533.1 100.1, 533.2 102.2, 534 103.9 C534.8 105.6, 536.8 108.1, 536.7 109.8 C536.6 111.5, 534.2 113.1, 533.4 114 C532.6 114.9, 533.3 115.4, 531.9 115.1 C530.5 114.8, 526.4 113.2, 525.1 112.2 C523.8 111.1, 524.6 109.6, 524.2 108.6 C523.9 107.6, 522.4 107.4, 522.9 106.1 C523.3 104.8, 525.8 101.4, 527.1 100.7 C528.4 100.1, 529.7 102.1, 530.5 102.2 C531.3 102.3, 531.8 101.6, 532.1 101.4"/><circle class="sk-f1" cx="552" cy="86" r="7"/><path class="sk-l1" d="M554.5 79.6 C556 80.1, 556.9 81.8, 557.7 82.9 C558.5 84, 559.6 84.7, 559.4 86.1 C559.2 87.6, 557.4 90.3, 556.3 91.5 C555.3 92.7, 554.3 93.1, 553.1 93.3 C551.8 93.5, 550.3 93.5, 548.9 92.6 C547.6 91.7, 545.5 89.3, 544.9 87.8 C544.4 86.3, 544.6 84.9, 545.4 83.6 C546.2 82.3, 548.4 80.8, 550 80.1 C551.5 79.4, 553.8 79.3, 554.6 79.2 C555.5 79.1, 555.2 79.2, 555 79.5 M551.7 78.1 C553.2 78, 556.5 79.8, 557.5 81.3 C558.5 82.7, 557.6 85.5, 557.5 86.8 C557.3 88.2, 557.2 88.7, 556.6 89.5 C556 90.4, 555.4 91.4, 554 91.9 C552.7 92.5, 549.6 93.2, 548.3 92.9 C547.1 92.7, 547 91.7, 546.6 90.3 C546.2 88.9, 545.4 86.2, 545.9 84.4 C546.4 82.6, 548.5 80.3, 549.6 79.5 C550.7 78.7, 551.7 79.9, 552.4 79.8 C553.2 79.6, 554 78.6, 554.3 78.7"/><path class="sk-l2 sk-thick" d="M477.8 126 C471.8 117.2, 462.2 111.4, 441.7 86 M480.7 125.8 C463.6 110.4, 448.1 94.6, 440.5 85.1"/><path class="sk-l2" d="M440.3 85.6 C443.2 86, 445.1 87.8, 452.1 88.5 M439.6 85.6 C442.4 86.8, 445.9 87.3, 453 89.5"/><path class="sk-l2" d="M439.9 86.7 C440.5 89.1, 441.9 91.7, 443.1 98.9 M439.8 86.1 C440.9 89.1, 441.5 91.7, 442.9 98.9"/><path class="sk-l2 sk-thick" d="M510.4 159 C520.7 166.7, 526.4 176.2, 553.3 197.1 M511.7 157.6 C522.6 168.7, 532.1 179.5, 551.7 198.5"/><path class="sk-l2" d="M552.6 197.9 C549 197.2, 547.1 196, 538.8 195.5 M552 198.3 C548.2 197.1, 545 196.2, 539.5 194.9"/><path class="sk-l2" d="M552.1 197.5 C551.6 195.1, 551.5 192.4, 548.7 185.4 M552.2 198.1 C551.4 194, 549.8 190.7, 549.1 185.4"/><text class="sk-t sk-b" x="300" y="318" font-size="21" text-anchor="middle">weights 25, 25 and 1</text></svg><figcaption>The three rules. The first alone allows collapse, so the two others hold the cloud open.</figcaption></figure>

## The setting

Two looks at the same $$N$$ inputs go through an encoder and a [projector](jepa-push-apart-or-balance.md). We get two tables of embeddings, $$S$$ and $$S'$$. Each has $$N$$ rows, one per input, and $$d$$ columns. We write $$s_{ij}$$ for the number in row $$i$$ and column $$j$$.

The paper writes $$Z$$ for these tables, and it calls the projector an *expander*, because it makes the embedding longer. We keep $$z$$ for the latent variable only.

For the hand work we use a batch of four points with two numbers each:

| | number 1 | number 2 |
|---|---|---|
| ball A | 1 | 0.6 |
| ball B | 1 | −0.2 |
| ball C | −1 | 0.2 |
| ball D | −1 | −0.6 |

Both columns have the mean 0. In the second look, every point is shifted by 0.3 in number 1.

## Term 1: invariance

The two looks should agree. This is the squared distance, averaged over the batch:

$$
\text{inv}(S, S') = \frac{1}{N} \sum_{i=1}^{N} \lVert s_i - s'_i \rVert^2
$$

By hand: every pair differs by 0.3 in one number, so the term is $$0.3^2 = 0.09$$.

This term alone allows the [cheat](jepa-collapse.md) from the collapse page: a constant makes it zero.

## Term 2: variance

Each column should keep a spread of at least $$\gamma = 1$$. The price is zero above this line, and it grows below it:

$$
\text{var}(S) = \frac{1}{d} \sum_{j=1}^{d} \max\Bigl(0,\; \gamma - \sqrt{\text{Var}(s_{\cdot j}) + \epsilon}\Bigr)
$$

$$\text{Var}(s_{\cdot j})$$ is the variance of column $$j$$ over the batch. $$\epsilon = 0.0001$$ keeps the root away from zero.

By hand, with the divisor $$N - 1 = 3$$:

- Number 1: the squares are 1, 1, 1, 1, so the variance is 4/3 and the standard deviation is 1.155. This is above 1. Price 0.
- Number 2: the squares are 0.36, 0.04, 0.04, 0.36, so the variance is 0.8/3 = 0.267 and the standard deviation is 0.516. Price $$1 - 0.516 = 0.484$$.

The average over the two columns is **0.242**.

The shape of this term is called a hinge. It does not ask for a spread of exactly 1. A column with the spread 5 is fine.

### Why the root matters

Why not put the variance itself into the hinge? Take two points at $$+\delta$$ and $$-\delta$$. Their variance is $$2\delta^2$$ and their standard deviation is $$\sqrt 2\, \delta$$. Now ask how strongly each one pushes the points apart when $$\delta$$ is small:

$$
\frac{d}{d\delta}\, 2\delta^2 = 4\delta \;\to\; 0, \qquad\qquad \frac{d}{d\delta} \sqrt{2}\,\delta = \sqrt{2}
$$

Near the collapse, the push of the variance fades away, exactly when you need it. The push of the standard deviation stays. (Only at a spread below about 0.01 does $$\epsilon$$ flatten this push too.) The authors call the root "crucial" for this reason.

## Term 3: covariance

Different columns should not move together. Take the covariance matrix of the batch,

$$
C = \frac{1}{N-1} \sum_{i=1}^{N} (s_i - \bar s)(s_i - \bar s)^\top,
$$

where $$\bar s$$ is the mean embedding. The diagonal holds the variances. The term charges for everything **off** the diagonal:

$$
\text{cov}(S) = \frac{1}{d} \sum_{j \ne k} C_{jk}^2
$$

By hand, multiply the two columns row by row: $$0.6 - 0.2 - 0.2 + 0.6 = 0.8$$. Divided by 3, this gives $$C_{12} = 0.267$$. The matrix is symmetric, so the entry appears twice: $$\text{cov} = \frac{1}{2}(0.0711 + 0.0711) = 0.071$$.

## Together

$$
L = \lambda\, \text{inv}(S, S') + \mu\, [\text{var}(S) + \text{var}(S')] + \nu\, [\text{cov}(S) + \text{cov}(S')]
$$

The authors use $$\lambda = \mu = 25$$ and $$\nu = 1$$. (This is the formula of the paper. The released code also takes averages in the first two terms, so the same weights mean something else there.)

A shift changes neither the variance nor the covariance, so the second look has the same values as the first one:

| Term | Value | Weight | Share of the loss |
|---|---|---|---|
| invariance | 0.09 | 25 | 2.25 |
| variance, both looks | 2 × 0.2418 | 25 | 12.09 |
| covariance, both looks | 2 × 0.071 | 1 | 0.14 |
| **sum** | | | **14.48** |

Most of the loss comes from number 2, which is too quiet.

Now give the three batches of the collapse page to the two cloud terms:

| Batch | var | cov | Verdict |
|---|---|---|---|
| square (±1, ±1) | 0 | 0 | healthy |
| line (1, 1), (1, 1), (−1, −1), (−1, −1) | 0 | **1.78** | the copies are found |
| speck, 1,000 times smaller than the square | **0.99** | 0 | the collapse is found |

On that page the spread missed the line and the rank missed the speck. Here each term covers the hole of the other one.

In code the whole loss fits in a few lines. This is the function of our toy:

```python
def vicreg(a, b, lam, mu, nu):                       # a, b: two looks, each batch x d
    def reg(s):
        s = s - s.mean(0)
        c = s.T @ s / (len(s) - 1)                   # covariance matrix, d x d
        off = c - torch.diag(torch.diag(c))          # without the diagonal
        var = F.relu(1 - torch.sqrt(s.var(0) + 1e-4)).mean()
        return var, off.square().sum() / s.size(1)
    (va, ca), (vb, cb) = reg(a), reg(b)
    inv = (a - b).square().sum(1).mean()
    return lam * inv + mu * (va + vb) + nu * (ca + cb)
```

> [!PAPER] Bardes, Ponce and LeCun (2022), VICReg · §1 · page 2
> [![Two branches with an encoder and an expander each. Variance and covariance act inside each branch, and the distance acts between them](/img/jepa/papers/g2-vicreg.png)](/img/jepa/papers/g2-vicreg.png)
>
> **What it says:** the distance $$s$$ connects the two branches. The "variance" term $$v$$ and the covariance term $$c$$ act inside each branch, on a batch.
>
> **What it means:** look at where the arrows go. The two terms against the collapse never compare one branch with the other. Each branch keeps its own cloud alive. So the two branches may have different networks, different sizes, even different kinds of data, such as an image and a text. Methods with a slow copy cannot do this so easily, because the copy must have the same shape.
>
> Watch the letters: here $$s$$ is a distance and $$Z$$ an embedding.

## Remove one term at a time

What does each rule do? Take it away and look. We trained our toy from the [collapse page](jepa-collapse.md) five times for each row. It has 4 hidden numbers of a ball, 32 sensors, embeddings of 8 numbers, and 2,000 steps.

| Loss | Weights | Spread | Effective rank, of 8 | Probe $$R^2$$ (lowest to highest) |
|---|---|---|---|---|
| all terms | 25, 25, 1 | 1.05 | 5.15 | **0.62** (0.51 to 0.71) |
| no covariance | 25, 25, 0 | 1.14 | **1.16** | 0.58 (0.53 to 0.62) |
| no variance | 25, 0, 1 | **0.0003** | 7.22 | 0.00 (−0.02 to 0.02) |
| no invariance | 0, 25, 1 | 1.17 | 7.99 | 0.35 (0.30 to 0.38) |
| weak variance, 2 runs | 25, 1, 1 | **0.0003** | 7.48 | −0.02 (both) |
| weak variance, 3 runs | 25, 1, 1 | 0.30 | **1.04** | 0.24 (0.19 to 0.29) |
| untrained | | 0.16 | 7.41 | 0.19 (0.17 to 0.21) |

<figure class="scene3d"><div class="scene3d-box" data-scene="jp_g2_tiles"></div><figcaption>The covariance matrix of one run during the training. Green towers are the variances, red ones the covariances, drawn without their sign. Switch a term off and watch which towers fall or rise.</figcaption></figure>

Three lessons:

- **Variance is the life insurance.** Without it our probe finds nothing, and the covariance term does not help: zero has no covariance either. With a weak variance term, two runs died like this and three became almost a line.
- **Covariance gives the width.** Without it the spread is perfect, and all eight numbers are nearly copies. But look at the last column: the probe hardly suffers. The information hides in seven tiny directions, and [our probe stretches them](jepa-collapse.md). Plain distances would not show it.
- **Invariance gives the meaning.** Without it the cloud has a rank of 7.99, but 81% of its variance is dust.

The authors did the same test on ImageNet, with a large network and 100 epochs:

> [!PAPER] Bardes, Ponce and LeCun (2022), VICReg · Appendix D · page 19, Table 7
> [![Table 7: invariance alone collapses, invariance with covariance collapses, invariance with variance gives 57.5, the full loss with weights 25, 25, 1 gives 68.6](/img/jepa/papers/g2-vicreg-table7.png)](/img/jepa/papers/g2-vicreg-table7.png)
>
> **What it says:** without the variance term the result is "collapse". Without covariance the network learns something, 57.5%. With all three terms and the right weights it reaches 68.6%.
>
> **What it means:** as in our toy, nothing lives without the variance term. The covariance term brings 11 points here, much more than in our toy. Now look at the rows (1, 1, 1), (1, 10, 1) and (10, 1, 1). All three terms are there, and it still collapses. The terms alone are no guarantee, the **weights** matter. Between (5, 5, 1) and (50, 50, 1) the result hardly moves, so there is a wide safe area. You only have to find it.

(The third row of the table says "Inv + Cov" with a weight of 0 for the invariance and 25 for the variance. Name and numbers do not fit together there, so we do not use this row.)

### Why a weak variance term shrinks the cloud

A model with one number shows it. Take $$d = 1$$, with the spread $$s$$. Some part $$\rho$$ of its variance is dust that differs between two looks. Two independent parts of dust make the mean squared distance $$2\rho s^2$$. Below the line, the loss is

$$
L(s) = 2\lambda\rho\, s^2 + 2\mu\,(1 - s)
$$

The first part wants a small cloud, and the second one a large cloud. Set the slope to zero, $$4\lambda\rho\, s - 2\mu = 0$$:

$$
s^* = \min\Bigl(1,\; \frac{\mu}{2\lambda\rho}\Bigr)
$$

With $$\lambda = \mu$$ and $$\rho = 0.5$$ the cloud rests exactly at 1. With $$\rho = 0.8$$ it rests at 0.625, because most of the number is dust. Now make $$\mu$$ ten times smaller than $$\lambda$$, and it rests at 0.0625. The network can lower $$\rho$$ by looking at the ball. But early in the training most of it is dust, and then a weak $$\mu$$ keeps little.

This is our own model, and it explains the shrinking only. With one number there is no covariance, so it cannot say why (1, 1, 1) failed on ImageNet.

## Barlow Twins: one matrix for everything

Barlow Twins appeared two months before VICReg, in March 2021. It is named after the neuroscientist Horace Barlow, who proposed that the brain removes redundancy from its signals.

It calculates one matrix between the two looks. Entry $$(j, k)$$ is the correlation of number $$j$$ in look one with number $$k$$ in look two, over the batch, with centred columns:

$$
\mathcal{C}_{jk} = \frac{\sum_i s_{ij}\, s'_{ik}}{\sqrt{\sum_i s_{ij}^2}\, \sqrt{\sum_i s'^{\,2}_{ik}}}
$$

> [!PAPER] Zbontar et al. (2021), Barlow Twins · §1 · page 1
> [![Two looks, two equal networks, a grey correlation matrix, and the target: a matrix with a black diagonal](/img/jepa/papers/g2-barlow.png)](/img/jepa/papers/g2-barlow.png)
>
> **What it says:** both looks pass the same network. The loss compares the correlation matrix of the outputs with the identity and tries to "make this matrix close to the identity".
>
> **What it means:** the picture on the right is the whole loss. Black diagonal: the looks agree. White elsewhere: no number repeats another one.

The goal is the identity matrix. Ones on the diagonal: each number, after scaling, agrees with itself in the other look. Zeros elsewhere: no straight-line relation between different numbers.

With 2,048 images and 8,192 numbers this goal cannot be reached. Centred tables with 2,048 rows have a rank of at most 2,047. The same holds for VICReg. Both losses pull towards a goal, and do not arrive.

$$
L_{BT} = \sum_j (1 - \mathcal{C}_{jj})^2 + \lambda \sum_{j \ne k} \mathcal{C}_{jk}^2
$$

with $$\lambda = 0.005$$ in the paper. By hand, with two identical looks:

| Batch | $$\mathcal{C}_{11}, \mathcal{C}_{22}$$ | $$\mathcal{C}_{12}$$ | Loss |
|---|---|---|---|
| square | 1, 1 | 0 | 0 |
| line | 1, 1 | 1 | 0.005 × 2 = 0.01 |
| our ball batch | 1, 1 | 0.447 | 0.005 × 2 × 0.2 = 0.002 |
| speck | 1, 1 | 0 | **0**, on paper |

The price of 0.01 for a pair of copies looks like nothing. But the real embedding has 8,192 numbers, so there are 67 million pairs. If all numbers were copies, the second term would be 335,503.

And the speck? A correlation has no size. Shrink both looks by the same factor, and the loss stays the same. So nothing in this formula holds the spread at 1, as VICReg's hinge does.

What about the exact point? A constant has no correlation at all: it is 0 divided by 0. The released code divides with a batch normalisation, which adds a tiny number below. Then a constant counts as correlation 0 and costs 1 for each number. So the point is expensive, and the size of the cloud is free. What counts is how well two looks agree, **compared with** the differences between inputs.

| | VICReg | Barlow Twins |
|---|---|---|
| Against the point | variance hinge | a constant cannot have correlation 1 |
| Size of the cloud | held near 1 or above | free |
| Against copies | covariance inside each look | correlation across the looks |
| Weights to tune | three, in fact two ratios | one |
| ResNet-50 and ResNet-101 as branches (100 epochs) | 68.1% | 65.3% |

## What the authors measured

All numbers are ImageNet with a ResNet-50, as the VICReg paper lists them. The linear classifier sits on the encoder, and the projector is gone:

| Method | Top-1 |
|---|---|
| SimCLR | 69.3% |
| Barlow Twins | 73.2% |
| VICReg, 1,000 epochs | 73.2% (mean of three runs) |
| BYOL | 74.3% |
| SwAV, without and with many small crops | 71.8% and 75.3% |
| with labels | 76.5% |

So the clean loss does not win the race. It reaches the group of the best of 2021 with fewer tricks, and the authors say "on par".

It has its own hunger. The projector must be **wide**. With 256 numbers in all its layers VICReg got 55.9%, with 8,192 it got 68.6% (100 epochs). Later work by Garrido and co-authors kept the hidden layers wide and changed only the output. They got 65.0% with 256 numbers, and 68.1% with 1,024 or 8,192. So most of the width is needed **inside**.

The batch matters less: 67.3% with 128 images, and 68.6% with 2,048. For this the authors tuned the learning rate for each size.

The terms also help other methods. SimSiam without batch normalisation in the projector and predictor fell to 35.1%. With the variance term added it came back to 67.3%.

## What second moments cannot see

Variance and covariance are **second moments**: averages of products of two numbers. How much can hide from them? Take three points:

$$
(-1, 1), \quad (0, -2), \quad (1, 1)
$$

Both columns have the mean 0. The spreads are 1 and 1.73, so the variance term is 0. The covariance is $$(-1 \cdot 1 + 0 \cdot (-2) + 1 \cdot 1)/2 = 0$$, so the covariance term is 0 as well. If the two looks agree, VICReg gives full marks.

But number 2 is $$3u^2 - 2$$, where $$u$$ is number 1. It holds **no** new information. It is a copy in disguise.

<figure class="fig sketch"><svg viewBox="0 0 600 344" role="img" aria-label="Left: a tilted line of points, covariance above 0: found. Right: points on a U-shaped curve, where one number is fully decided by the other, covariance 0: not found."><text class="sk-t sk-b" x="150" y="32" font-size="23" text-anchor="middle">a line</text><text class="sk-t sk-b" x="450" y="32" font-size="23" text-anchor="middle">a curve</text><path class="sk-l0 sk-dash" d="M298.3 15 C302 72.9, 300.6 129.5, 298.7 299 M299.5 15.9 C300.4 115, 301.7 214.3, 299.9 299.4"/><path class="sk-l0" d="M46.8 153.7 C87.1 149.8, 130.7 150.6, 253.7 153.1 M45.8 151.1 C123.6 150.4, 200 151.8, 254.3 151"/><path class="sk-l0" d="M149.7 54.7 C152.6 90.7, 150.2 131.3, 150.9 245.5 M150.2 54.4 C149.8 128.6, 150.7 204.8, 150.9 246.9"/><path class="sk-l0" d="M344.6 151.6 C386.4 156, 429.6 155.1, 552.1 153.9 M346.5 151.7 C389.8 152.8, 434.7 153.1, 553.2 152.5"/><path class="sk-l0" d="M451.6 52.5 C452.7 93.3, 454.2 131.9, 449.2 246.3 M451 55 C449.6 100.1, 449.7 144.9, 449.6 246.3"/><circle class="sk-f1" cx="76" cy="226" r="8"/><path class="sk-l1" d="M78.8 219.8 C80.4 220.2, 82.4 220.6, 83.1 222 C83.8 223.5, 83.3 226.7, 82.8 228.2 C82.4 229.8, 81.8 230.4, 80.6 231.3 C79.4 232.3, 77.1 233.8, 75.6 233.9 C74.1 233.9, 72.7 232.6, 71.5 231.4 C70.3 230.2, 68.7 228.5, 68.4 226.7 C68.1 225, 69 222.1, 69.8 220.7 C70.7 219.3, 71.7 218.5, 73.4 218.4 C75.2 218.3, 79.2 219.8, 80.4 220.2 C81.5 220.6, 80.6 221, 80.4 220.8 M74.6 218.8 C76.2 218.2, 78.2 217.1, 79.4 217.9 C80.7 218.6, 81.6 221.9, 82.3 223.3 C83.1 224.6, 84 224.9, 83.8 226.1 C83.5 227.3, 81.8 229.2, 80.7 230.5 C79.7 231.8, 78.9 233.8, 77.5 233.8 C76.2 233.8, 74.2 232, 72.6 230.7 C71.1 229.4, 68.7 227.2, 68.1 226.1 C67.5 224.9, 68.1 225, 69.1 223.8 C70.2 222.6, 73.4 219.7, 74.3 218.9 C75.2 218.2, 74.4 219, 74.3 219.2"/><circle class="sk-f1" cx="105.6" cy="196.4" r="8"/><path class="sk-l1" d="M107.1 189.7 C108.8 190, 111.2 191, 112.2 191.9 C113.1 192.8, 113.1 193.7, 112.9 195.1 C112.7 196.6, 112.2 199.3, 111.1 200.7 C110 202.1, 107.9 203.3, 106.5 203.6 C105.1 203.8, 104.1 202.8, 102.6 202.2 C101.2 201.5, 98.4 201.2, 97.7 199.7 C96.9 198.2, 97.5 194.7, 98.2 193.2 C98.9 191.7, 100 191.5, 101.6 190.9 C103.2 190.4, 106.7 190, 107.7 189.7 C108.7 189.5, 107.7 189.7, 107.7 189.5 M101.9 190.3 C103.1 189.4, 105.3 187.8, 106.7 188.2 C108 188.6, 108.7 191.3, 110 192.8 C111.2 194.3, 113.9 195.4, 113.9 196.9 C114 198.5, 111.7 201.2, 110.2 202.2 C108.8 203.2, 106.5 202.6, 105.4 202.9 C104.2 203.3, 104.2 204.9, 103.3 204.4 C102.3 204, 100.1 202.2, 99.5 200.2 C98.9 198.2, 99.6 194, 99.7 192.3 C99.9 190.5, 100.3 190.1, 100.5 189.7 C100.7 189.3, 100.3 189.7, 100.8 189.7"/><circle class="sk-f1" cx="135.2" cy="166.8" r="8"/><path class="sk-l1" d="M133.1 160.1 C134.4 159.9, 137.1 159.3, 138.6 160 C140.1 160.6, 142 162.6, 142.4 164.2 C142.8 165.8, 141.6 168.2, 141.2 169.6 C140.7 171, 140.7 171.9, 139.5 172.7 C138.3 173.5, 135.7 174.6, 134.1 174.6 C132.4 174.6, 130.9 174, 129.7 172.5 C128.5 171.1, 127.1 167.7, 127.1 165.9 C127.2 164.1, 129 162.8, 130.2 161.8 C131.3 160.8, 133.3 160.4, 134.2 159.9 C135.1 159.4, 135.5 158.9, 135.5 158.8 M137.2 160.9 C138.2 161.2, 139.6 161.5, 140.6 163 C141.6 164.5, 143.1 168.6, 143.2 170.1 C143.3 171.6, 142.1 171.3, 140.9 172 C139.7 172.7, 138 174.1, 135.9 174.4 C133.9 174.7, 129.8 174.5, 128.7 173.5 C127.6 172.5, 129.2 170.1, 129.1 168.3 C129 166.6, 127.5 164.6, 128.1 162.9 C128.6 161.2, 130.8 158.7, 132.4 158.1 C134.1 157.5, 136.9 159.3, 137.9 159.5 C138.9 159.6, 138.5 158.9, 138.4 159.2"/><circle class="sk-f1" cx="164.8" cy="137.2" r="8"/><path class="sk-l1" d="M161.5 129 C162.9 128.3, 165.3 130, 166.9 130.7 C168.5 131.5, 170.3 132.2, 171.3 133.4 C172.3 134.7, 173.1 136.6, 172.8 138.3 C172.6 139.9, 171.3 142.4, 170 143.4 C168.8 144.4, 167.3 144.3, 165.6 144.2 C163.9 144.1, 161.5 143.7, 160 142.8 C158.5 141.8, 157.2 140.3, 156.7 138.7 C156.2 137.1, 156.1 134.5, 157 133.2 C157.9 131.8, 161 131.4, 162.1 130.7 C163.3 130, 163.9 128.9, 163.9 128.8 M167.8 128.2 C169.5 128.7, 171 131.2, 171.6 132.6 C172.3 133.9, 171.7 134.4, 171.7 136.2 C171.8 138, 172.9 142, 171.9 143.2 C170.9 144.5, 167.9 143.7, 165.8 143.8 C163.8 143.8, 160.7 144.3, 159.6 143.6 C158.4 142.8, 159.1 140.9, 158.9 139.2 C158.8 137.6, 158 135.3, 158.5 133.6 C159.1 132, 160.9 129.9, 162.3 129.2 C163.8 128.4, 166.4 129.3, 167.4 129.2 C168.3 129.2, 168.2 128.6, 168.1 128.8"/><circle class="sk-f1" cx="194.4" cy="107.6" r="8"/><path class="sk-l1" d="M197.9 99.4 C199.4 99.9, 201.1 102.6, 201.8 104.1 C202.5 105.6, 202.7 106.8, 202.2 108.6 C201.8 110.3, 200.4 113.4, 198.9 114.5 C197.4 115.7, 194.8 115.6, 193.2 115.5 C191.6 115.4, 190.2 115, 189.3 113.8 C188.4 112.6, 188.3 110.1, 187.9 108.3 C187.5 106.5, 186.3 104.4, 187 103.2 C187.6 101.9, 189.9 101.4, 191.7 100.8 C193.5 100.2, 196.4 99.5, 197.6 99.8 C198.8 100.1, 199.1 102.4, 199 102.7 M195 99 C196.4 99.1, 197.9 101.2, 199.3 102.3 C200.6 103.4, 203.3 104, 203.4 105.5 C203.4 107, 200.7 109.3, 199.4 111.1 C198.2 112.9, 197.2 115.8, 195.7 116.2 C194.2 116.6, 191.6 114.5, 190.5 113.4 C189.4 112.4, 189.7 111.6, 189 110.1 C188.2 108.6, 185.9 106.1, 185.9 104.5 C185.9 102.8, 187.8 101.3, 189 100.5 C190.3 99.6, 192.5 99.6, 193.4 99.2 C194.4 98.9, 194.5 98, 194.5 98.5"/><circle class="sk-f1" cx="224" cy="78" r="8"/><path class="sk-l1" d="M224 69.3 C225.5 69.3, 227.2 70.4, 228.6 71.8 C230 73.1, 232.1 75.6, 232.2 77.6 C232.4 79.6, 230.4 82.5, 229.4 83.8 C228.4 85, 227.8 85, 226.4 85.1 C224.9 85.3, 222 85.2, 220.5 84.6 C219 83.9, 217.7 82.8, 217.3 81.4 C216.8 79.9, 217.2 77.5, 217.6 75.8 C218.1 74.1, 218.8 72.4, 219.9 71.3 C221.1 70.2, 223.4 69.3, 224.3 69.2 C225.1 69.2, 225 70.6, 225 70.9 M222.2 70 C223.3 69.7, 225.2 71.3, 226.7 72.1 C228.3 72.9, 230.9 73.2, 231.5 74.8 C232 76.5, 230.5 80.3, 230.1 82 C229.6 83.8, 230.2 84.4, 228.8 85.1 C227.4 85.9, 223.2 86.6, 221.6 86.4 C220 86.3, 220 85.5, 219.2 84.2 C218.4 82.9, 216.8 80.7, 216.8 78.7 C216.8 76.6, 218.2 73.5, 219.2 71.9 C220.2 70.4, 222 69.5, 222.8 69.4 C223.7 69.4, 224.1 71.5, 224.2 71.7"/><circle class="sk-f1" cx="366" cy="88" r="8"/><path class="sk-l1" d="M364.6 79.5 C366.1 79.3, 368 80.5, 369.6 81.6 C371.2 82.7, 373.3 84.8, 374 86.2 C374.7 87.6, 374.7 88.3, 374 90 C373.2 91.6, 371.2 94.8, 369.5 95.9 C367.9 97, 366 96.9, 364.3 96.5 C362.7 96.2, 360.4 95.2, 359.6 93.8 C358.7 92.4, 358.8 90.2, 359 88.2 C359.3 86.2, 359.4 83.4, 360.9 81.9 C362.4 80.4, 366.5 79.4, 368 79.2 C369.6 79.1, 370.7 80.8, 370.4 81.1 M365.1 80.9 C366.9 80.7, 368.6 81.2, 369.8 81.7 C370.9 82.2, 371.2 82.5, 371.8 83.8 C372.3 85, 373.1 87.6, 372.9 89.2 C372.8 90.8, 372.2 92.4, 370.9 93.5 C369.6 94.5, 366.6 95.3, 365.1 95.5 C363.6 95.7, 363.4 95.5, 362 94.5 C360.7 93.4, 357.5 91.1, 357 89.2 C356.4 87.3, 357.3 84.8, 358.6 83.2 C359.8 81.6, 363.9 79.8, 364.6 79.5 C365.4 79.2, 362.9 81.5, 363 81.5"/><circle class="sk-f1" cx="387" cy="143.125" r="8"/><path class="sk-l1" d="M384.4 135.4 C385.6 134.7, 388 134.5, 389.3 134.9 C390.5 135.4, 391.1 136.5, 392 137.9 C393 139.3, 394.9 141.4, 394.8 143.3 C394.7 145.1, 392.7 147.8, 391.4 149.1 C390.2 150.3, 388.6 150.5, 387.3 150.8 C386 151.1, 384.7 151.8, 383.5 151 C382.3 150.1, 380.8 147.6, 380.1 145.8 C379.4 144, 378.3 142.1, 379.2 140.3 C380.1 138.4, 384.3 135.6, 385.5 134.7 C386.7 133.8, 386.9 134.6, 386.6 134.9 M383.8 137.1 C385.1 136.5, 386.7 136.5, 388.4 136.6 C390.1 136.8, 393.2 136.6, 394.2 137.9 C395.2 139.3, 395 142.7, 394.6 144.7 C394.2 146.7, 393.1 148.7, 391.9 150 C390.7 151.4, 388.9 152.8, 387.6 152.8 C386.3 152.7, 385.3 151.1, 384 149.8 C382.6 148.4, 380.2 146.5, 379.6 144.9 C379.1 143.2, 380 141.4, 380.4 139.7 C380.8 138, 381.6 135.4, 382.2 134.9 C382.8 134.3, 384 136.3, 384.2 136.6"/><circle class="sk-f1" cx="408" cy="182.5" r="8"/><path class="sk-l1" d="M409.9 174.5 C411.3 175, 412.7 177.8, 413.5 179.4 C414.3 181.1, 414.8 182.9, 414.6 184.4 C414.5 186, 413.5 187.8, 412.4 188.8 C411.4 189.8, 410 190.3, 408.3 190.4 C406.6 190.6, 403.6 190.8, 402.3 189.6 C401 188.4, 400.6 185, 400.4 183.2 C400.3 181.5, 400.7 180.4, 401.5 178.9 C402.3 177.5, 403.5 175.1, 405.2 174.3 C406.8 173.6, 410.5 174.5, 411.5 174.5 C412.6 174.6, 411.5 174.4, 411.6 174.7 M410.4 174 C412 174.2, 415.9 176.1, 416.6 177.9 C417.4 179.7, 415.6 183, 414.9 184.8 C414.2 186.6, 414 187.7, 412.5 188.7 C410.9 189.7, 407.1 190.7, 405.5 190.7 C403.8 190.6, 403.2 189.7, 402.6 188.3 C401.9 186.8, 401.6 183.9, 401.7 181.9 C401.9 179.9, 403 177.5, 403.5 176.3 C404.1 175.1, 403.7 175.1, 405 174.8 C406.2 174.4, 409.6 174.1, 411 174.3 C412.4 174.4, 413 175.7, 413.1 175.8"/><circle class="sk-f1" cx="429" cy="206.125" r="8"/><path class="sk-l1" d="M429.6 197.7 C431 197.7, 432.8 199.2, 433.9 200.3 C434.9 201.4, 435.9 202.6, 435.9 204.4 C436 206.2, 435.1 209.7, 434.3 211.1 C433.4 212.6, 432.2 212.8, 430.6 213.2 C429.1 213.6, 426.5 214.1, 424.9 213.5 C423.4 212.9, 421.8 211, 421.3 209.6 C420.7 208.1, 420.8 206.4, 421.4 204.9 C422.1 203.4, 423.5 201.6, 424.9 200.3 C426.3 199.1, 429.2 197.7, 429.9 197.5 C430.7 197.3, 429.4 198.8, 429.6 199.1 M432.5 197.6 C433.8 198, 435.5 199, 435.9 200.6 C436.3 202.2, 435.1 205.2, 435 207.3 C434.8 209.4, 435.7 212.3, 434.9 213.3 C434.1 214.3, 431.7 213.6, 430 213.4 C428.3 213.1, 425.9 212.9, 424.7 211.7 C423.5 210.5, 423.3 207.5, 422.9 206.1 C422.4 204.8, 421.4 204.7, 422 203.5 C422.5 202.3, 424.6 200, 426.2 199 C427.9 197.9, 431.1 197.2, 431.9 197.1 C432.7 197, 431.4 197.9, 431 198.4"/><circle class="sk-f1" cx="450" cy="214" r="8"/><path class="sk-l1" d="M449.3 205.8 C450.9 205.3, 452.6 205, 453.8 205.9 C455 206.7, 456 208.9, 456.7 210.8 C457.3 212.7, 458 215.5, 457.8 217.3 C457.5 219.1, 456.3 220.8, 455 221.8 C453.7 222.7, 451.7 223.6, 450 223.2 C448.3 222.9, 446.2 221.2, 444.8 219.9 C443.5 218.6, 441.9 217.1, 442 215.3 C442 213.5, 443.7 210.6, 444.9 209 C446.2 207.3, 448.7 205.8, 449.6 205.4 C450.4 205, 449.8 206.1, 449.9 206.5 M451.1 205.8 C452.7 205.8, 453.8 206.2, 455 207.6 C456.2 209, 457.7 212.2, 458.1 214 C458.5 215.9, 458.4 217.1, 457.2 218.6 C456.1 220.2, 453 222.8, 451.3 223.4 C449.6 224.1, 448.2 223.4, 447 222.5 C445.8 221.6, 444.7 219.7, 444.2 217.9 C443.7 216.1, 443.4 213.5, 443.9 211.8 C444.5 210.1, 446.1 208.9, 447.6 207.6 C449.1 206.4, 452 204.8, 452.7 204.5 C453.5 204.1, 452.5 205.2, 452.1 205.5"/><circle class="sk-f1" cx="471" cy="206.125" r="8"/><path class="sk-l1" d="M466.9 198.9 C468.3 198.2, 471.8 198, 473.4 198.4 C475.1 198.9, 475.9 200.5, 476.8 201.7 C477.6 202.8, 478.5 203.6, 478.5 205.3 C478.5 207, 477.7 210.3, 476.8 211.8 C475.9 213.3, 474.6 214, 472.9 214.4 C471.3 214.8, 468.3 215.1, 466.7 214 C465 212.9, 463.7 209.7, 463.1 207.8 C462.5 205.8, 462.4 203.9, 463.3 202.3 C464.1 200.6, 467 198.7, 468.3 198 C469.5 197.3, 470.5 198.1, 470.7 198.1 M469.7 198.4 C471.5 198, 475.9 197.9, 477.2 199 C478.6 200.1, 477.9 202.9, 477.7 205 C477.5 207, 477 209.8, 476.1 211.3 C475.2 212.9, 473.7 213.7, 472.6 214.2 C471.5 214.6, 470.6 214.6, 469.4 214 C468.3 213.4, 466.8 212.1, 465.7 210.5 C464.6 208.9, 462.8 206.1, 462.8 204.5 C462.8 202.8, 464.5 202.1, 465.7 200.8 C467 199.4, 469.5 196.9, 470.2 196.3 C470.9 195.6, 469.6 196.4, 469.9 197"/><circle class="sk-f1" cx="492" cy="182.5" r="8"/><path class="sk-l1" d="M494.6 175.5 C496.2 175.7, 497 176.9, 497.8 178.1 C498.7 179.4, 499.9 181.4, 499.6 183 C499.4 184.6, 497.7 186.4, 496.4 187.5 C495 188.6, 493 189.6, 491.6 189.6 C490.2 189.6, 488.9 188.6, 487.9 187.5 C486.9 186.4, 486.2 184.6, 485.6 183.1 C484.9 181.5, 483.7 179.3, 484.3 178.1 C484.9 176.9, 487.4 176.4, 489.1 176 C490.7 175.6, 493.2 175.5, 494.2 175.5 C495.3 175.4, 495.3 175.6, 495.5 175.6 M491.6 176.4 C493 176.1, 494.6 174.9, 496 175.6 C497.5 176.3, 500.1 179, 500.4 180.5 C500.8 182, 498.6 183.3, 498.1 184.5 C497.5 185.8, 498.1 187.5, 497 188.2 C496 188.9, 493.5 189, 491.9 188.8 C490.3 188.5, 488.5 188, 487.4 186.8 C486.3 185.5, 485.2 182.7, 485.2 181.4 C485.2 180.1, 486.4 180.3, 487.3 178.9 C488.3 177.6, 490.4 174.3, 491 173.4 C491.6 172.6, 491.2 173.6, 491 173.9"/><circle class="sk-f1" cx="513" cy="143.125" r="8"/><path class="sk-l1" d="M514.3 135.9 C515.9 135.9, 517 137.3, 518.1 138.4 C519.2 139.5, 520.5 140.9, 520.8 142.3 C521.2 143.7, 521.1 145.4, 520.3 146.9 C519.5 148.4, 517.7 150.9, 516.1 151.5 C514.5 152.1, 512.2 151.3, 510.6 150.4 C509 149.6, 507.1 147.8, 506.5 146.2 C505.8 144.6, 506.1 142.5, 506.5 140.9 C506.9 139.3, 507.6 137.7, 508.8 136.8 C510 135.9, 512.4 136, 513.5 135.7 C514.6 135.5, 515 135.4, 515.2 135.4 M510.3 134.6 C511.8 134, 513.2 135, 514.7 136 C516.3 136.9, 518.8 138.6, 519.7 140.2 C520.5 141.8, 520.1 144, 519.8 145.7 C519.6 147.4, 519 149.4, 518.1 150.4 C517.2 151.4, 515.9 152.1, 514.4 151.7 C513 151.2, 511 148.5, 509.3 147.6 C507.6 146.6, 505 147, 504.4 145.8 C503.9 144.7, 504.6 142.2, 505.8 140.8 C507 139.4, 510.7 138, 511.8 137.5 C512.8 136.9, 512.3 137.6, 512.1 137.7"/><circle class="sk-f1" cx="534" cy="88" r="8"/><path class="sk-l1" d="M531.8 81.1 C533.2 80.6, 536.4 80.7, 538 81.1 C539.6 81.5, 540.9 82.2, 541.5 83.7 C542.1 85.2, 542.1 88.3, 541.5 90.2 C541 92, 539.5 94, 538.2 94.8 C536.8 95.6, 535.2 95.1, 533.5 94.9 C531.8 94.6, 529 94.5, 527.9 93.4 C526.8 92.2, 526.9 89.6, 527.1 88.2 C527.3 86.7, 527.7 85.8, 528.9 84.6 C530.2 83.3, 533.8 81, 534.7 80.5 C535.6 80.1, 534.5 81.6, 534.3 81.6 M529 80.6 C530.6 79.6, 535 80.2, 536.7 80.8 C538.3 81.3, 537.9 83, 538.7 84.2 C539.5 85.3, 541.3 86.1, 541.4 87.6 C541.5 89.2, 540.3 92.1, 539 93.3 C537.7 94.6, 535 94.9, 533.7 95.3 C532.4 95.7, 532.4 96.5, 531.3 95.8 C530.2 95.1, 527.8 93.2, 527.2 91.2 C526.6 89.2, 527.4 85.2, 527.7 83.8 C528.1 82.4, 529 82.9, 529.4 82.7 C529.8 82.5, 529.5 82.7, 530 82.6"/><text class="sk-t sk-c3 sk-b" x="150" y="282" font-size="20" text-anchor="middle">covariance above 0</text><text class="sk-t sk-cbad sk-b" x="450" y="282" font-size="20" text-anchor="middle">covariance 0</text><text class="sk-t sk-b" x="300" y="330" font-size="20" text-anchor="middle">the second copy is a copy too, and nobody sees it</text></svg><figcaption>Covariance asks one question only: is there a straight-line relation?</figcaption></figure>

A wide projector makes such disguises easy, because it can calculate squares and products of a few numbers. So the matrix behind the projector can look good, while the encoder in front of it uses few directions.

Should one worry? Nobody has shown that this hurts in every case. Yet it is a clear hole. There are two ways to close it. One can test more than pairs, or one can name the **whole** shape that the cloud should have. The second way leads to LeJEPA, and to the question why this shape is a [Gaussian](jepa-why-a-gaussian.md).

## Summary

- VICReg has three terms: two looks agree, each number keeps a spread of 1, and no two numbers are correlated. The weights are 25, 25 and 1.
- In our toy, no variance means total collapse, and no covariance means eight near copies (rank 1.16). No invariance means a full cloud that is mostly dust.
- On ImageNet the authors report collapse without variance, 57.5% without covariance, and 68.6% with all.
- The terms need the right weights. With (1, 1, 1) the real network collapsed too.
- The standard deviation pushes near zero, and the variance does not. That is why the root is there.
- Barlow Twins asks for a correlation matrix equal to the identity, with one weight.
- Both see only variances and straight-line relations. A number that is the square of another one can pass.

There is one more way to stay alive, and it is the strangest. It adds no term at all, and its loss would love to collapse. [The next page](jepa-the-slow-teacher.md) asks why it does not.

## References

- A. Bardes, J. Ponce, Y. LeCun, [VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning](https://arxiv.org/abs/2105.04906), 2021, ICLR 2022.
- J. Zbontar, L. Jing, I. Misra, Y. LeCun, S. Deny, [Barlow Twins: Self-Supervised Learning via Redundancy Reduction](https://arxiv.org/abs/2103.03230), 2021.
- Q. Garrido, Y. Chen, A. Bardes, L. Najman, Y. LeCun, [On the Duality between Contrastive and Non-Contrastive Self-Supervised Learning](https://arxiv.org/abs/2206.02574), 2022, ICLR 2023.
- Our scripts: `code/jepa/g2_toy.py` and `code/jepa/g2_hand.py`.
