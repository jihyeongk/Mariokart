-- Read-only USA ROM observations. Addresses and sources are documented in docs/navigation.md.
local M = {}
local ROM_SHA1 = "579c48e211ae952530ffc8738709f078d5dd215e"
local function u16(address) return mainmemory.read_u16_be(address) end
local function s16(address) return mainmemory.read_s16_be(address) end
local function u32(address) return mainmemory.read_u32_be(address) end
local function float(address) return mainmemory.readfloat(address, true) end
local function pointer(address)
    local value = u32(address) - 0x80000000
    assert(value >= 0 and value < 0x400000, "Invalid RDRAM path pointer")
    return value
end
local function supported()
    assert(string.lower(gameinfo.getromhash()) == ROM_SHA1, "Telemetry requires unmodified USA Mario Kart 64")
    assert(s16(0xDC5A0) == 8, "Telemetry currently supports Luigi Raceway only")
    assert(u32(0xDC538) == 2 and u32(0xDC53C) == 2, "Telemetry requires 2-player VS")
end
function M.track(run)
    supported()
    local count = u16(0x1645C8)
    assert(count > 100 and count < 2000, "Invalid track point count")
    local base = pointer(0x164550)
    assert(base + count*8 < 0x400000, "Track exceeds RDRAM")
    local points = {}
    for i=0,count-1 do
        local p = base+i*8
        points[#points+1] = string.format("[%d,%d,%d]", s16(p), s16(p+2), s16(p+4))
    end
    return string.format('{"schema":1,"run_id":"%s","course":8,"rom_sha1":"%s","points":[%s]}', run, ROM_SHA1, table.concat(points, ","))
end
function M.observe(run, sequence)
    supported()
    local p = 0xF6990 + 0xDD8 -- P2; never written
    return string.format('{"schema":1,"run_id":"%s","sequence":%d,"frame":%d,"course":8,"player":2,"rom_sha1":"%s","type":%d,"x":%.9g,"y":%.9g,"z":%.9g,"yaw":%d,"vx":%.9g,"vz":%.9g,"speed":%.9g,"lap":%d,"nearest":%d,"path_count":%d,"effects":%d}',
        run, sequence, emu.framecount(), ROM_SHA1, u16(p), float(p+0x14), float(p+0x18), float(p+0x1C),
        u16(p+0x2E), float(p+0x34), float(p+0x3C), float(p+0x94), mainmemory.read_s32_be(0x164394),
        u16(0x16443A), u16(0x1645C8), u32(p+0xBC))
end
return M
