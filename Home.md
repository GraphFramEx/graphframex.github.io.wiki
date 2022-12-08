# GraphFramEx: How to integrate your method?

This Wiki page will help you test your new explainability method for
GNNs on two node classification tasks. If the method passes both tests,
it will be possible to integrate it into the GraphFramEx systematic
evaluation framework and compare your method to the existing ones on
synthetic and real datasets.

## Overview: GraphFramEx

GraphFramEx is a systematic evaluation framework that helps users fairly
compare multiple explainability methods on [Graph Neural
Networks](https://en.wikipedia.org/wiki/Graph%20neural%20network)
(GNNs). Currently, this framework is only available for node
classification tasks. It is a useful tool to compare multiple methods on
similar grounds. For additional information about the many possibilities
that GraphFramEx offers, we refer the reader to the paper "[GraphFramEx:
Towards Systematic Evaluation of Explainability Methods for Graph Neural
Networks](https://arxiv.org/pdf/2206.09677.pdf)"

## Test your method

You have developed a new explainability method and you would like to
know how it ranks among the existing ones using the systematic
evaluation framework GraphFramEx. Before we can integrate it into the
framework, your method must pass two tests that confirm that it has a
valid format and can run on our code.

### Format

Before running the tests, the method must be formatted in a predefined way. 
We introduce some notations. 

Let ![f1] represent the graph with ![f2] denoting the node set and ![f3] as the edge set. The numbers of nodes and edges are denoted by N and M, respectively. A graph can be described by an adjacency matrix ![f4], with ![f5] if there is an edge connecting node i and j, and ![f6] otherwise. In addition, nodes in ![f7] are associated with ![f8]-dimensional features, denoted by ![f9].


[f1]: http://chart.apis.google.com/chart?cht=tx&chl=G=(\mathcal{V},\mathcal{E})
[f2]: http://chart.apis.google.com/chart?cht=tx&chl=\mathcal{V}=\{v_1,v_2...v_N\}
[f3]: http://chart.apis.google.com/chart?cht=tx&chl=\mathcal{E}\subseteq\mathcal{V}{\times}\mathcal{V}
[f4]: http://chart.apis.google.com/chart?cht=tx&chl=\mathbf{A}\in\{0,1\}^{N{\times}N}
[f5]: http://chart.apis.google.com/chart?cht=tx&chl=a_{ij}=1
[f6]: http://chart.apis.google.com/chart?cht=tx&chl=a_{ij}=0
[f7]: http://chart.apis.google.com/chart?cht=tx&chl=\mathcal{V}
[f8]: http://chart.apis.google.com/chart?cht=tx&chl=d
[f9]: http://chart.apis.google.com/chart?cht=tx&chl=\mathbf{X}\in\mathbb{R}^{N{\times}d}

#### Arguments

The method takes six arguments:

  - `model`: the trained GNN model,
  - `data`: a Pytorch geometric [Data
    object](https://pytorch-geometric.readthedocs.io/en/latest/modules/data.html)
    describing the graph,
  - `node_idx`: the index of the target node to be explained,
  - `target`: the true or predicted label of the target node,
  - `device`: the device on which the code is run (CPU or CUDA),
  - `args`: the default parameters.

The pytorch class Data (or object `data`) contains all the important
node-level and edge-level attributes of a graph. Its parameters are:

  - `x` (Tensor) – Node feature matrix with shape [N, d].
  - `edge_index` (LongTensor) – Graph connectivity in COO format with
    shape [2, M].
  - `edge_weight` (Tensor) – Edge feature matrix with shape [M,].
  - `y` (Tensor) – Node-level ground-truth labels with shape [N,].
  - `train_mask, val_mask, test_mask` (Tensor) - Masks on the nodes to
    split the graph into train, val and test sets with shape [N,]
    each.

#### Output

The explainability method should return a mask on the edges, `edge_mask`
![f10] and eventually a mask on the node features,
`node_feat_mask` ![f11] if it applies on all nodes
similarly or ![f12] if it applies differently
for each node.

[f10]: http://chart.apis.google.com/chart?cht=tx&chl=\in\mathbb{R}^{M}
[f11]: http://chart.apis.google.com/chart?cht=tx&chl=\in\mathbb{R}^{d}
[f12]: http://chart.apis.google.com/chart?cht=tx&chl=\in\mathbb{R}^{N{\times}d}

If your method does not generate any mask on the node features,
`node_feat_mask = None`. 
If your method produces a mask on the nodes,
convert it into a mask on the edges by calling the function:

``` python
def node_attr_to_edge(edge_index, node_mask):
    edge_mask = np.zeros(edge_index.shape[1])
    edge_mask += node_mask[edge_index[0].cpu().numpy()]
    edge_mask += node_mask[edge_index[1].cpu().numpy()]
    return edge_mask
```

### Run the code

Follow the next step to run the tests on your explainability method. The
code in test\_method.py contains two tests: one on BA-House, a synthetic
dataset, and one on Cora, a real dataset.

1. Clone the [github repository](https://github.com/DS3Lab/GraphFramEx).

2. Create a new python file in the folder `code` (at the same level as
`main.py`) that you call `new_method.py`. Write here your new method
using the previous format. You function should look like:

``` python
def new_method(model, data, node_idx, target, device, args):
   ...
   return edge_mask, node_feat_mask
```

3. Run the file `test_method.py` with the command:

``` shell
python code/test_method.py
```

Problem running the code? Contact us with your question and a description of the situation.

## References

\[1\]  Amara, K.; Ying, R. (2022). [[GraphFramEx: Towards Systematic Evaluation of Explainability Methods for Graph Neural Networks.|https://arxiv.org/pdf/2206.09677.pdf]]

\[2\] [[Pytorch Geometric |https://pytorch-geometric.readthedocs.io/en/latest/modules/data.html#torch_geometric.data.Data]]. _pytorch-geometric.readthedocs.io_

