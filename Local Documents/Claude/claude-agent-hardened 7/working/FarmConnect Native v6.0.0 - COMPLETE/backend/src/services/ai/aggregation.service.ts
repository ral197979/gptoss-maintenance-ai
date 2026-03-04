import prisma from '../../lib/prisma';

interface HarvestRecord {
  id: string;
  cropType: string;
  farmLocation: string;
  expectedDate: Date;
  quantity: number;
  quality?: string;
}

interface AggregationGroupRecord {
  farmerIds: string[];
  totalQuantity: number;
  avgQuality: string;
  deliveryWindow?: Date[];
}

interface AggregationOpportunity {
  groupId?: string;
  farmerCount: number;
  totalQuantity: number;
  priceIncrease: number;
  negotiatingPower: number;
  recommendedAction: string;
}

export class AggregationService {
  
  /**
   * Find aggregation opportunity for a harvest
   */
  async findAggregationOpportunity(harvest: HarvestRecord): Promise<AggregationOpportunity | null> {
    // Find existing groups for same crop type and region
    const existingGroups = await prisma.aggregationGroup.findMany({
      where: {
        cropType: harvest.cropType,
        region: harvest.farmLocation,
        status: { in: ['FORMING', 'ACTIVE'] },
        expiresAt: { gte: harvest.expectedDate }
      }
    });

    // Check if any group is suitable
    for (const group of existingGroups) {
      const deliveryDateMatch = this.checkDeliveryDateMatch(group, harvest.expectedDate);
      
      if (deliveryDateMatch && group.farmerIds.length < 50) {
        return {
          groupId: group.id,
          farmerCount: group.farmerIds.length,
          totalQuantity: group.totalQuantity + harvest.quantity,
          priceIncrease: this.calculatePriceIncrease(group),
          negotiatingPower: this.calculateNegotiatingPower(group),
          recommendedAction: 'Join existing group to increase collective bargaining power'
        };
      }
    }

    // Check if we should create a new group
    const potentialMembers = await this.findPotentialGroupMembers(harvest);
    
    if (potentialMembers.length >= 3) {
      return {
        farmerCount: potentialMembers.length + 1,
        totalQuantity: potentialMembers.reduce((sum, m) => sum + m.quantity, harvest.quantity),
        priceIncrease: this.estimatePriceIncreaseForNewGroup(potentialMembers.length + 1),
        negotiatingPower: this.estimateNegotiatingPower(potentialMembers.length + 1),
        recommendedAction: 'Create new aggregation group with nearby farmers'
      };
    }

    return null;
  }

  /**
   * Find or create aggregation group
   */
  async findOrCreateGroup(harvest: HarvestRecord) {
    // Try to find existing group
    const existingGroup = await prisma.aggregationGroup.findFirst({
      where: {
        cropType: harvest.cropType,
        region: harvest.farmLocation,
        status: 'FORMING',
        expiresAt: { gte: harvest.expectedDate }
      }
    });

    if (existingGroup) {
      return existingGroup;
    }

    // Create new group
    const deliveryWindow = [
      new Date(harvest.expectedDate.getTime() - 7 * 24 * 60 * 60 * 1000), // 7 days before
      new Date(harvest.expectedDate.getTime() + 7 * 24 * 60 * 60 * 1000)  // 7 days after
    ];

    return prisma.aggregationGroup.create({
      data: {
        name: `${harvest.cropType} - ${harvest.farmLocation} - ${harvest.expectedDate.toLocaleDateString()}`,
        cropType: harvest.cropType,
        region: harvest.farmLocation,
        totalQuantity: harvest.quantity,
        avgQuality: harvest.quality || 'Grade B',
        deliveryWindow,
        status: 'FORMING',
        farmerIds: [],
        targetBuyers: [],
        expiresAt: new Date(harvest.expectedDate.getTime() + 30 * 24 * 60 * 60 * 1000)
      }
    });
  }

  /**
   * Calculate price increase from aggregation
   */
  calculatePriceIncrease(group: AggregationGroupRecord): number {
    const baseIncrease = 10; // 10% base increase
    
    // Size bonus: larger groups get better prices
    const sizeBonus = Math.min(15, group.farmerIds.length * 0.5);
    
    // Volume bonus: more quantity = better bargaining
    const volumeBonus = Math.min(10, Math.log10(group.totalQuantity) * 2);
    
    // Quality bonus: uniform quality adds value
    const qualityBonus = group.avgQuality === 'Organic' || group.avgQuality === 'Grade A' ? 5 : 0;
    
    return Math.round(baseIncrease + sizeBonus + volumeBonus + qualityBonus);
  }

  /**
   * Calculate negotiating power score (1-100)
   */
  calculateNegotiatingPower(group: AggregationGroupRecord): number {
    let power = 50; // Base power
    
    // Farmer count impact
    power += Math.min(20, group.farmerIds.length * 0.8);
    
    // Volume impact
    if (group.totalQuantity > 1000) power += 10;
    if (group.totalQuantity > 5000) power += 10;
    if (group.totalQuantity > 10000) power += 10;
    
    return Math.min(100, Math.round(power));
  }

  /**
   * Find potential group members (nearby farmers with similar harvests)
   */
  private async findPotentialGroupMembers(harvest: HarvestRecord) {
    const dateRange = {
      start: new Date(harvest.expectedDate.getTime() - 14 * 24 * 60 * 60 * 1000),
      end: new Date(harvest.expectedDate.getTime() + 14 * 24 * 60 * 60 * 1000)
    };

    return prisma.harvest.findMany({
      where: {
        cropType: harvest.cropType,
        farmLocation: harvest.farmLocation,
        expectedDate: {
          gte: dateRange.start,
          lte: dateRange.end
        },
        status: { in: ['PLANNED', 'GROWING'] },
        id: { not: harvest.id }
      },
      take: 50
    });
  }

  /**
   * Check if harvest delivery date matches group window
   */
  private checkDeliveryDateMatch(group: AggregationGroupRecord, harvestDate: Date): boolean {
    if (!group.deliveryWindow || group.deliveryWindow.length !== 2) {
      return false;
    }

    const [start, end] = group.deliveryWindow;
    return harvestDate >= start && harvestDate <= end;
  }

  /**
   * Estimate price increase for a new group
   */
  private estimatePriceIncreaseForNewGroup(memberCount: number): number {
    const base = 10;
    const memberBonus = memberCount * 1.5;
    return Math.round(base + memberBonus);
  }

  /**
   * Estimate negotiating power for potential group
   */
  private estimateNegotiatingPower(memberCount: number): number {
    return Math.min(95, 50 + memberCount * 2);
  }

  /**
   * Match aggregation groups with buyers
   */
  async matchWithBuyers(groupId: string) {
    const group = await prisma.aggregationGroup.findUnique({
      where: { id: groupId },
      include: { harvests: true }
    });

    if (!group) {
      throw new Error('Group not found');
    }

    // Find matching buyer requests
    const buyerRequests = await prisma.buyerRequest.findMany({
      where: {
        cropType: group.cropType,
        quantity: { lte: group.totalQuantity * 1.2 }, // Allow 20% flexibility
        status: 'OPEN'
      }
    });

    // Notify buyers
    for (const request of buyerRequests) {
      await prisma.marketAlert.create({
        data: {
          type: 'NEW_SUPPLY',
          priority: 'HIGH',
          title: `Aggregated ${group.cropType} Available`,
          message: `${group.totalQuantity} units of ${group.cropType} from ${group.farmerIds.length} farmers. Quality: ${group.avgQuality}`,
          targetBuyers: [request.buyerId],
          cropType: group.cropType,
          affectedRegions: [group.region],
          actionUrl: `/marketplace/groups/${groupId}`
        }
      });
    }

    return buyerRequests;
  }

  /**
   * Finalize group negotiation
   */
  async finalizeNegotiation(groupId: string, buyerId: string, agreedPrice: number) {
    const group = await prisma.aggregationGroup.update({
      where: { id: groupId },
      data: {
        status: 'COMPLETED',
        negotiatedPrice: agreedPrice
      },
      include: { harvests: true }
    });

    // Notify all farmers in the group
    for (const farmerId of group.farmerIds) {
      await prisma.marketAlert.create({
        data: {
          type: 'BEST_TIME_SELL',
          priority: 'URGENT',
          title: 'Group Sale Completed!',
          message: `Your collective bargaining succeeded! Sale price: $${agreedPrice} per unit (${this.calculatePriceIncrease(group)}% above market)`,
          targetFarmers: [farmerId],
          cropType: group.cropType,
          affectedRegions: [group.region],
          priceChange: this.calculatePriceIncrease(group)
        }
      });
    }

    return group;
  }
}

export const aggregationService = new AggregationService();
