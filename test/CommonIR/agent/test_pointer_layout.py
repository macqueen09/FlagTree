"""Check SSA pointer reshaping without importing an accelerator runtime."""

import unittest

import numpy as np

from reference import Pointer
from tensor_reference import TensorProgram


class PointerLayoutTests(unittest.TestCase):

    def setUp(self):
        self.vm = TensorProgram({"ops": [], "types": {}}, [], [])
        self.ptr = Pointer(3, np.array([9, 3, 5, 7, 2, 1], dtype=np.int64))

    def transform(self, name, source, layout, **attrs):
        result = self.vm.apply({"name": name, "attrs": attrs}, [source], "tensor<" + layout + "x!tt.ptr<f16>>")
        self.assertIsInstance(result, Pointer)
        self.assertEqual(result.number, self.ptr.number)
        return result

    def test_layouts(self):
        tile = self.transform("tt.reshape", self.ptr, "2x3")
        np.testing.assert_array_equal(tile.offsets, [[9, 3, 5], [7, 2, 1]])
        column = self.transform("tt.expand_dims", tile, "2x1x3", axis=1)
        np.testing.assert_array_equal(column.offsets, [[[9, 3, 5]], [[7, 2, 1]]])
        swapped = self.transform("tt.trans", tile, "3x2", order=[1, 0])
        np.testing.assert_array_equal(swapped.offsets, [[9, 7], [3, 2], [5, 1]])
        np.testing.assert_array_equal(self.ptr.offsets, [9, 3, 5, 7, 2, 1])

    def test_inconsistent_shape(self):
        with self.assertRaises(ValueError):
            self.transform("tt.reshape", self.ptr, "2x2")
        with self.assertRaisesRegex(ValueError, "pointer layout shape"):
            self.transform("tt.expand_dims", self.ptr, "1x6", axis=1)
