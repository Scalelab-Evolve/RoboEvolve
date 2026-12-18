"""GPU equivalents of the original linear resolve and directional FXAA filter."""
import math
import torch
import torch.nn.functional as F


def srgb_to_linear(rgb):
    v = rgb.float() / 255.
    return torch.where(v <= .04045, v / 12.92, ((v + .055) / 1.055).pow(2.4))


def linear_to_srgb(v):
    v = v.clamp(0, 1)
    return (torch.where(v <= .0031308, v * 12.92, 1.055 * v.pow(1/2.4) - .055) * 255).round().clamp(0, 255).to(torch.uint8)


def blocks(value, scale):
    n, h, w, c = value.shape
    if h % scale or w % scale:
        raise ValueError("Camera dimensions must be divisible by composite_supersampling")
    return value.reshape(n, h//scale, scale, w//scale, scale, c)


def resolve_color(value, scale):
    if scale == 1:
        return value
    rgb = linear_to_srgb(blocks(srgb_to_linear(value[..., :3]), scale).mean((2, 4)))
    if value.shape[-1] == 4:
        rgb = torch.cat((rgb, blocks(value[..., 3:].float(), scale).mean((2, 4)).round().to(torch.uint8)), -1)
    return rgb


def resolve_nearest(value, scale):
    return value if scale == 1 else blocks(value, scale)[:, :, scale//2, :, scale//2]


def resolve_mean(value, scale):
    return value if scale == 1 else blocks(value, scale).mean((2, 4))


def downsample_lanczos(image, scale):
    """Separable Lanczos-3 RGB resolve, matching the old Gaussian render filter."""
    value = image.float()
    for axis in (2,1):
        length = value.shape[axis]
        center = (torch.arange(length//scale, device=value.device)+.5)*scale-.5
        taps = torch.arange(-3*scale+1, 3*scale+1, device=value.device)
        indices = center.floor().long()[:,None]+taps
        distance = (indices-center[:,None])/scale
        weights = torch.sinc(distance)*torch.sinc(distance/3)
        weights *= (distance.abs() < 3) & (indices >= 0) & (indices < length)
        weights /= weights.sum(-1,keepdim=True)
        selected = value.index_select(axis,indices.clamp(0,length-1).flatten())
        shape = list(value.shape); shape[axis:axis+1] = list(indices.shape)
        selected = selected.reshape(shape)
        weight_shape = [1]*selected.ndim; weight_shape[axis:axis+2] = list(weights.shape)
        value = (selected*weights.reshape(weight_shape)).sum(axis+1).clamp(0,255).round()
    return value.to(torch.uint8)


def antialias_rgb(rgb, options):
    """Port of the legacy edge-only filter; no temporal state or geometry blur."""
    if not options["enabled"] or options["method"] == "none" or min(rgb.shape[1:3]) < 2:
        return rgb
    n, h, w, _ = rgb.shape
    luma = (rgb.float() * rgb.new_tensor([.299, .587, .114], dtype=torch.float32)).sum(-1) / 255.
    p = F.pad(luma[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
    north, south, west, east = p[:, :-2, 1:-1], p[:, 2:, 1:-1], p[:, 1:-1, :-2], p[:, 1:-1, 2:]
    neighbours = torch.stack((luma, north, south, west, east))
    low, high = neighbours.amin(0), neighbours.amax(0)
    edge = high-low >= torch.maximum(high*options["edge_threshold"], high.new_tensor(options["edge_threshold_min"]))
    batch, y, x = torch.where(edge)
    if not len(x):
        return rgb
    center, north, south, west, east = [v[batch, y, x] for v in (luma, north, south, west, east)]
    nw, ne, sw, se = p[batch,y,x], p[batch,y,x+2], p[batch,y+2,x], p[batch,y+2,x+2]
    horizontal = 2*(north+south-2*center).abs()+(nw+sw-2*west).abs()+(ne+se-2*east).abs()
    vertical = 2*(west+east-2*center).abs()+(nw+ne-2*north).abs()+(sw+se-2*south).abs()
    along_x = horizontal >= vertical
    negative, positive = torch.where(along_x,north,west), torch.where(along_x,south,east)
    toward_negative = (negative-center).abs() >= (positive-center).abs()
    neighbour = torch.where(toward_negative,negative,positive)
    average, gradient = (center+neighbour)*.5, (neighbour-center).abs()*.25
    normal = torch.where(toward_negative,-.5,.5)
    xf, yf = x.float(), y.float()
    edge_x, edge_y = xf+torch.where(along_x,0.,normal), yf+torch.where(along_x,normal,0.)

    def sample(array, sx, sy):
        sx, sy = sx.clamp(0,w-1), sy.clamp(0,h-1)
        x0, y0 = sx.long(), sy.long()
        x1, y1 = (x0+1).clamp(max=w-1), (y0+1).clamp(max=h-1)
        wx, wy = sx-x0, sy-y0
        if array.ndim == 4:
            wx, wy = wx[:,None], wy[:,None]
        return ((array[batch,y0,x0]*(1-wx)+array[batch,y0,x1]*wx)*(1-wy)
                +(array[batch,y1,x0]*(1-wx)+array[batch,y1,x1]*wx)*wy)

    distances, differences, found = [], [], []
    for sign in (-1,1):
        distance = torch.full_like(center, options["span_max"])
        difference, done = torch.zeros_like(center), torch.zeros_like(center,dtype=torch.bool)
        for step in range(1, math.ceil(options["span_max"])+1):
            travel = min(step, options["span_max"])
            delta = sample(luma,edge_x+sign*travel*along_x,edge_y+sign*travel*~along_x)-average
            reached = ~done & (delta.abs() >= gradient)
            distance = torch.where(reached,travel,distance)
            difference = torch.where(reached,delta,difference)
            done |= reached
        distances.append(distance); differences.append(difference); found.append(done)
    closer = distances[0] <= distances[1]
    diff = torch.where(closer,*differences)
    valid = torch.where(closer,*found) & ((diff < 0) != (center < average))
    shift = torch.where(valid,.5-torch.minimum(*distances)/(distances[0]+distances[1]),0.)
    neighbourhood = (2*(north+south+west+east)+nw+ne+sw+se)/12.
    sub = ((neighbourhood-center).abs()/(high[batch,y,x]-low[batch,y,x]).clamp(min=1e-6)).clamp(0,1)
    sub = (sub.square()*(3-2*sub)).square()*options["subpixel"]
    varies = torch.where(along_x,east-west,south-north).abs() > gradient
    shift = torch.maximum(shift,torch.where(varies,sub,0.)).clamp(max=.5)*normal*2
    filtered = sample(rgb,xf+torch.where(along_x,0.,shift),yf+torch.where(along_x,shift,0.))
    output = rgb.clone()  # Derived image; original native observations stay borrowed.
    output[batch,y,x] = filtered.clamp(0,255).round().to(torch.uint8)
    return output
