{
  fetchurl,
  linkFarm,
}:
let
  owner = "RadixArk";
  repository = "Qwen4-35B-A3B-NVFP4";
  commitSha = "b5e5f103d0413640b83981af5b9cb932fd0e6d53";

  pinnedFiles = [
    {
      name = "model-00001-of-00011.safetensors";
      sha256 = "566336d97ebfd9aeb83093cf024d40a73240790201dc6c4010e3aa442f189f63";
    }
    {
      name = "model-00002-of-00011.safetensors";
      sha256 = "8cb0444328c504137fca8ade50c3b4a9f6220cdd94c4a41e25a0bd77d30d5ab5";
    }
    {
      name = "model-00003-of-00011.safetensors";
      sha256 = "af172e98b6e71431dcaf0ce3c54c418af3b5771703d15d6bb11c19e52de9d35a";
    }
    {
      name = "model-00004-of-00011.safetensors";
      sha256 = "082608a9178ef1ef898637e4efcdf538db94a22257f704cc9d359254e13950f3";
    }
    {
      name = "model-00005-of-00011.safetensors";
      sha256 = "8fbb9547980711d6650a4711561d72df9495c657912726d5c567cf24070a970b";
    }
    {
      name = "model-00006-of-00011.safetensors";
      sha256 = "ffb28872f4e6b7ded5d607543b3efe7a2e4227997cd6688b8d3a22da18c4899f";
    }
    {
      name = "model-00007-of-00011.safetensors";
      sha256 = "a9c6ee89bdf9226257a667c6dde66d8a9ae981f1ae8282a8c8937439642b5bd3";
    }
    {
      name = "model-00008-of-00011.safetensors";
      sha256 = "44312db528b88f06f84f33a2b18a5c8635ecbfa9d56fbfb10ab4474d2564239d";
    }
    {
      name = "model-00009-of-00011.safetensors";
      sha256 = "268bd47f06b70c160ecd70a151e2ed5cc18c30af3c3b3f939b7841445fc8a307";
    }
    {
      name = "model-00010-of-00011.safetensors";
      sha256 = "090252248c2837f16c172572f091256ec74f6af20f6911c111b66f9273f3168e";
    }
    {
      name = "model-00011-of-00011.safetensors";
      sha256 = "367f88bb517355a26207ba4414cec3eca215340f5c0816bf7f2e21a9f29dade5";
    }
    {
      name = "tokenizer-compat/tokenizer.json";
      sha256 = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e";
    }
  ];

  fetchPinnedFile =
    { name, sha256 }:
    {
      inherit name;
      path =
        (fetchurl {
          url = "https://huggingface.co/${owner}/${repository}/resolve/${commitSha}/${name}";
          inherit sha256;
        }).overrideAttrs
          {
            preferLocalBuild = true;
            allowSubstitutes = false;
          };
    };
in
(linkFarm "qwen4-35b-a3b-nvfp4-${builtins.substring 0 8 commitSha}" (
  map fetchPinnedFile pinnedFiles
)).overrideAttrs
  {
    preferLocalBuild = true;
    allowSubstitutes = false;
  }
