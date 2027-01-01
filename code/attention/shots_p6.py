"""The highlighted passages of the maths pages. Usage: python shots_p6.py   -> public/img/attention/papers/p6-*.png"""
import paper_shots
from paper_shots import shot


shot('p6-softmax-gradient', '1704.00805', page=4, anchor='Proposition 2. The Jacobian of the softmax function', highlight=['Proposition 2. The Jacobian of the softmax function and Hessian of the log-sum-exp function'], above=12, below=78)
shot('p6-rope-complex', '2104.09864', page=3, anchor='We begin with a simple case with a dimension', highlight=['We begin with a simple case with a dimension', 'make use of the geometric property of vectors on a 2D plane and its complex form'], above=6, below=104)
shot('p6-transmla', '2502.07864', page=0, anchor='By compressing 93% of the KV cache in LLaMA-2-7B', highlight=['By compressing 93% of the KV cache in LLaMA-2-7B', 'while maintaining meaningful output'], above=34, below=46, x0_min=130)
shot('p6-flash-blocks', '2205.14135', page=4, anchor='Therefore if we keep track of some extra statistics', highlight=['one block at a'], above=70, below=28)
shot('p6-fwp-capacity', '2102.11174', page=2, anchor='In linear attention, information is stored in a matrix', highlight=['the respective keys need to be orthogonal', 'associations will result in a retrieval error'], above=0, below=122)
shot('p6-mamba-gate', '2312.00752', page=7, anchor='the classical gating mechanism of RNNs is an instance', highlight=['the classical gating mechanism of RNNs is an instance of our selection mechanism for SSMs'], above=14, below=122)
