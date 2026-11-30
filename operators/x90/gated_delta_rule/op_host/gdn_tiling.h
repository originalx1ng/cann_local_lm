#pragma once
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(GdnTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, tokens);
  TILING_DATA_FIELD_DEF(uint32_t, has_g);
  TILING_DATA_FIELD_DEF(float, scale);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(ChunkGatedDeltaRule, GdnTilingData)
}  // namespace optiling
