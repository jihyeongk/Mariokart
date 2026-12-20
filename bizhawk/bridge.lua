-- Load this script through BizHawk Tools > Lua Console after loading MK64.
local root = "C:/Users/hoho2/PycharmProjects/Mariokart"
local path = root .. "/runtime/action.txt"
local player = 2
local last_id = nil
local remaining = 0
local action = nil
local buttons = {"A", "B", "Z", "R", "L", "Start", "DPad U", "DPad D", "DPad L", "DPad R", "C Up", "C Down", "C Left", "C Right"}

local function release()
    joypad.setanalog({["X Axis"] = "", ["Y Axis"] = ""}, player)
end
event.onexit(release, "MK64 release analog")

local function read_action()
    local file = io.open(path, "r")
    if not file then return end
    local line = file:read("*l")
    file:close()
    if not line then return end
    local id, x, y, a, b, z, r, frames = line:match("^(%S+) (%-?%d+) (%-?%d+) ([01]) ([01]) ([01]) ([01]) (%d+)$")
    if not id or id == last_id then return end
    x, y, frames = tonumber(x), tonumber(y), tonumber(frames)
    if math.abs(x) > 127 or math.abs(y) > 127 or frames < 1 or frames > 120 then return end
    last_id = id
    remaining = frames
    action = {x = x, y = y, A = a == "1", B = b == "1", Z = z == "1", R = r == "1"}
end

console.log("MK64 input bridge: human P1, external controller P2")
console.log("Action file: " .. path)
console.log("P2 controller keys:")
console.log(joypad.get(player))
-- Ignore an old command when restarting the script.
read_action()
remaining = 0
release()
while true do
    read_action()
    if remaining > 0 then
        local output = {}
        for _, name in ipairs(buttons) do output[name] = false end
        output.A, output.B, output.Z, output.R = action.A, action.B, action.Z, action.R
        joypad.set(output, player)
        joypad.setanalog({["X Axis"] = action.x, ["Y Axis"] = action.y}, player)
        remaining = remaining - 1
    else
        release()
    end
    emu.frameadvance()
end
