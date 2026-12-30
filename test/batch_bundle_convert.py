import unittest

import torch

from tools.batch_bundle_convert import pack_bundle, unpack_bundle


class BatchBundleConvertTests(unittest.TestCase):
    def test_round_trip(self):
        emb = {"string_to_param": {"*": torch.ones(2)}}
        lora = pack_bundle({"lora_unet.alpha": torch.tensor(1.0)}, {"my-emb": emb})
        lora, emb_dict = unpack_bundle(lora, False)
        self.assertEqual(list(lora), ["lora_unet.alpha"])
        self.assertTrue(
            torch.equal(emb_dict["my-emb"]["string_to_param"]["*"], torch.ones(2))
        )

    def test_rejects_embedding_names_with_a_path(self):
        for name in ("/tmp/evil", "sub/evil"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                unpack_bundle(
                    {f"bundle_emb.{name}.string_to_param.*": torch.ones(1)}, False
                )


if __name__ == "__main__":
    unittest.main()
